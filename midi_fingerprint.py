#!/usr/bin/env python3
"""Group the MIDI files that hold the same composition, by pitch fingerprints and metadata.

Titles alone do not tell which files hold the same piece: one composition is spelled many ways, and a file can hold
several. Two performances are therefore linked if any of these holds:

  Label         the same metadata (e.g. composer and title); a missing field matches only a missing field.
  Content       they share at least 20 pitch 8-grams, and at least 10% of the smaller fingerprint.
  Rare content  they share at least 10 rare 8-grams (found in at most 5 files), and at least 2% of the smaller
                fingerprint.

The fingerprint of a file is the set of distinct 8-grams of its pitch sequence. Onsets at most 35 ms after the onset
before them are one chord, read from the lowest pitch to the highest, with a repeated pitch kept once. Timing,
durations and velocities are not used. Groups are the connected components of the links.

Usage:
    midi-fingerprint maestro-v3.0.0.csv --out groups.csv [--links links.csv]
    midi-fingerprint folder/ --out groups.csv

The input is a metadata CSV that names the MIDI files, or a folder (searched recursively; no labels). The MIDI files are
only read. See README.md.
"""
import argparse
import csv
import os
import sys
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components

__version__ = "0.1.0"

NGRAM = 8
CHORD_GAP = 0.035          # seconds
MIN_SHARED, MIN_CONTAINMENT = 20, 0.10
RARE_FILES, MIN_RARE_SHARED, MIN_RARE_CONTAINMENT = 5, 10, 0.02
# 8 pitches of 7 bits each fit a uint64, so different 8-grams never collide
_PACK = np.uint64(1) << np.arange(0, 7 * NGRAM, 7, dtype=np.uint64)


# ---------------------------------------------------------------------------------------------------- fingerprints
def midi_onsets(path):
    """(onset times in seconds, pitches) of every note of a MIDI file, drum tracks left out."""
    import pretty_midi
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        midi = pretty_midi.PrettyMIDI(path)
    notes = [(n.start, n.pitch) for inst in midi.instruments if not inst.is_drum for n in inst.notes]
    return np.array([t for t, _ in notes], dtype=float), np.array([p for _, p in notes], dtype=np.int64)


def fingerprint(start, pitch, chord_gap=CHORD_GAP):
    """Sorted array of the distinct pitch 8-grams, each packed into a uint64. Empty for fewer than 8 notes."""
    start, pitch = np.asarray(start, dtype=float), np.asarray(pitch, dtype=np.int64)
    if len(pitch) < NGRAM:
        return np.zeros(0, np.uint64)
    order = np.argsort(start, kind="stable")
    start, pitch = start[order], pitch[order]
    chord = np.concatenate([[0], np.cumsum(np.diff(start) > chord_gap)])
    # np.unique sorts by chord, then by pitch, and keeps a pitch struck twice in one chord once
    seq = (np.unique(chord * 128 + pitch) % 128).astype(np.uint64)
    if len(seq) < NGRAM:
        return np.zeros(0, np.uint64)
    return np.unique((np.lib.stride_tricks.sliding_window_view(seq, NGRAM) * _PACK).sum(axis=1, dtype=np.uint64))


def fingerprint_file(path):
    return fingerprint(*midi_onsets(path))


def _try_fingerprint(path):
    try:
        return fingerprint_file(path), None
    except Exception as e:  # pretty_midi and mido raise many types on a broken file
        return None, f"{type(e).__name__}: {e}"


# ----------------------------------------------------------------------------------------------- links and groups
def find_links(fingerprints, min_shared=MIN_SHARED, min_containment=MIN_CONTAINMENT, rare_files=RARE_FILES,
               min_rare_shared=MIN_RARE_SHARED, min_rare_containment=MIN_RARE_CONTAINMENT):
    """Every linked pair of files, as a dict of arrays: a < b (positions in `fingerprints`), shared and rare_shared
    (8-grams in common), containment and rare_containment (those as a share of the smaller fingerprint), and
    content and rare (which rule links the pair)."""
    n, size = len(fingerprints), np.array([len(f) for f in fingerprints], dtype=np.int64)

    def matches(key, shared, rare_shared):
        """The pairs that a rule links, out of candidates with key a * n + b."""
        a, b = key // max(n, 1), key % max(n, 1)
        smaller = np.maximum(np.minimum(size[a], size[b]), 1)
        out = dict(a=a, b=b, shared=shared, containment=shared / smaller, rare_shared=rare_shared,
                   rare_containment=rare_shared / smaller)
        out["content"] = (shared >= min_shared) & (out["containment"] >= min_containment)
        out["rare"] = (rare_shared >= min_rare_shared) & (out["rare_containment"] >= min_rare_containment)
        linked = out["content"] | out["rare"]
        return {k: v[linked] for k, v in out.items()}

    found = [matches(*(np.zeros(0, np.int64),) * 3)]      # no pairs, for when there is nothing to compare
    if size.sum():
        grams, column, files_with = np.unique(np.concatenate(fingerprints), return_inverse=True, return_counts=True)
        M = sparse.csr_matrix((np.ones(len(column), np.int32), (np.repeat(np.arange(n), size), column.ravel())),
                              shape=(n, len(grams)))
        common, rare = M[:, files_with >= 2], M[:, (files_with >= 2) & (files_with <= rare_files)]
        keep = max(1, min(min_shared, min_rare_shared))
        for lo in range(0, n, 2000):                      # blocks of rows, to bound the memory
            s = (common[lo:lo + 2000] @ common.T).tocoo()
            r = (rare[lo:lo + 2000] @ rare.T).tocoo()
            up = (s.data >= keep) & (s.row + lo < s.col)
            key = (s.row[up].astype(np.int64) + lo) * n + s.col[up]
            order = np.argsort(key)
            key, shared, rare_shared = key[order], s.data[up][order], np.zeros(up.sum(), np.int64)
            rkey = (r.row.astype(np.int64) + lo) * n + r.col
            at = np.searchsorted(key, rkey)
            ok = at < len(key)
            ok[ok] = key[at[ok]] == rkey[ok]
            rare_shared[at[ok]] = r.data[ok]
            # keep the linked pairs only: the candidates of all blocks together can grow with n squared
            found.append(matches(key, shared.astype(np.int64), rare_shared))
    return {k: np.concatenate([f[k] for f in found]) for k in found[0]}


def group_files(links, labels, files):
    """Group number of every file, from 1. Groups are the connected components of `links` and of equal labels, and
    are numbered in the order of their name: the lowest label (its fields joined by " - ") among their files.

    labels: one tuple of strings per file, "" for a missing field. A file whose fields are all missing has no label:
    it is linked by content only, and its path stands in for the label."""
    n, first = len(files), {}
    same = [first.setdefault(lab, i) if any(lab) else i for i, lab in enumerate(labels)]
    rows = np.concatenate([np.arange(n), links["a"]])
    cols = np.concatenate([np.array(same, dtype=np.int64), links["b"]])
    _, comp = connected_components(sparse.coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)), directed=False)
    name = {}
    for c, lab, f in zip(comp, labels, files):
        key = (" - ".join(lab) if any(lab) else f, f)
        name[c] = min(name.get(c, key), key)
    number = {c: k for k, c in enumerate(sorted(name, key=name.get), 1)}
    return np.array([number[c] for c in comp], dtype=np.int64)


# ----------------------------------------------------------------------------------------------------- command line
def read_input(args):
    """(files, paths, labels): files as they are named in the CSV, or relative to the folder."""
    if os.path.isdir(args.input):
        files = sorted(os.path.relpath(os.path.join(d, f), args.input) for d, _, fs in os.walk(args.input)
                       for f in fs if f.lower().endswith((".mid", ".midi")))
        if not files:
            sys.exit(f"no .mid or .midi files under {args.input}")
        return files, [os.path.join(args.input, f) for f in files], [()] * len(files)
    with open(args.input, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        rows, columns = list(reader), reader.fieldnames or []
    missing = [c for c in [args.file_column] + args.label_columns if c not in columns]
    if missing:
        sys.exit(f"{args.input} has no column {', '.join(missing)}; its columns are: {', '.join(columns)}\n"
                 f"(set --file_column or --label_columns)")
    if not rows:
        sys.exit(f"{args.input} has no data rows")
    root = args.root or os.path.dirname(os.path.abspath(args.input))
    files = [r[args.file_column].strip() for r in rows]
    if len(set(files)) < len(files):
        sys.exit(f"{args.input} lists a file more than once, e.g. {Counter(files).most_common(1)[0][0]}")
    return files, [os.path.join(root, f) for f in files], \
        [tuple((r[c] or "").strip() for c in args.label_columns) for r in rows]


def load(args):
    """(files, labels, fingerprints) of the files that could be read."""
    files, paths, labels = read_input(args)
    there = [os.path.isfile(p) for p in paths]
    if not any(there):
        sys.exit(f"none of the {len(files)} files exist, e.g. {paths[0]}\n(set --root to the folder they are in)")
    todo = [i for i, ok in enumerate(there) if ok]
    with ProcessPoolExecutor(args.procs) as ex:
        results = list(ex.map(_try_fingerprint, [paths[i] for i in todo], chunksize=8))
    bad = [(files[i], e) for i, (_, e) in zip(todo, results) if e]
    if len(todo) < len(files):
        print(f"warning: {len(files) - len(todo)} of {len(files)} listed files do not exist and are left out",
              file=sys.stderr)
    for f, e in bad:
        print(f"warning: left out, cannot be read: {f} ({e})", file=sys.stderr)
    ok = [(i, fp) for i, (fp, e) in zip(todo, results) if not e]
    if not ok:
        sys.exit(f"none of the {len(files)} files could be read; nothing written")
    return [files[i] for i, _ in ok], [labels[i] for i, _ in ok], [fp for _, fp in ok]


def write_csv(path, header, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows([header, *rows])
    print(f"wrote {path}")


def write_links(path, files, links):
    order = np.argsort(-links["containment"], kind="stable")
    x = {k: v[order].tolist() for k, v in links.items()}
    rule = ["both" if c and r else "content" if c else "rare" for c, r in zip(x["content"], x["rare"])]
    write_csv(path, ["file_a", "file_b", "shared", "containment", "rare_shared", "rare_containment", "rule"],
              [[files[a], files[b], s, f"{c:.4f}", rs, f"{rc:.4f}", r] for a, b, s, c, rs, rc, r in
               zip(x["a"], x["b"], x["shared"], x["containment"], x["rare_shared"], x["rare_containment"], rule)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=__version__)
    ap.add_argument("input", help="metadata CSV, or a folder of MIDI files")
    ap.add_argument("--out", required=True, help="write one row per file here (CSV): file, label, group, group_size")
    ap.add_argument("--links", help="also write every linked pair of files here (CSV)")
    ap.add_argument("--root", help="folder the CSV's file names are relative to (default: the CSV's own folder)")
    ap.add_argument("--file_column", default="midi_filename", help="CSV column with the file names (%(default)s)")
    ap.add_argument("--label_columns", nargs="*", default=["canonical_composer", "canonical_title"],
                    help="CSV columns that together name the composition (default: MAESTRO's composer and title); "
                         "give none to compare the notes only")
    ap.add_argument("--min_shared", type=int, default=MIN_SHARED, help="content link: 8-grams shared (%(default)s)")
    ap.add_argument("--min_containment", type=float, default=MIN_CONTAINMENT,
                    help="... and their share of the smaller fingerprint (%(default)s)")
    ap.add_argument("--rare_files", type=int, default=RARE_FILES,
                    help="an 8-gram is rare if at most this many files have it (%(default)s)")
    ap.add_argument("--min_rare_shared", type=int, default=MIN_RARE_SHARED,
                    help="rare link: rare 8-grams shared (%(default)s)")
    ap.add_argument("--min_rare_containment", type=float, default=MIN_RARE_CONTAINMENT,
                    help="... and their share of the smaller fingerprint (%(default)s)")
    ap.add_argument("--procs", type=int, default=(os.cpu_count() or 2) // 2 or 1, help="worker processes")
    args = ap.parse_args()

    files, labels, fps = load(args)
    links = find_links(fps, args.min_shared, args.min_containment, args.rare_files, args.min_rare_shared,
                       args.min_rare_containment)
    group = group_files(links, labels, files).tolist()
    size, n_labels = Counter(group), len({lab for lab in labels if any(lab)})
    content, rare = int(links["content"].sum()), int((links["rare"] & ~links["content"]).sum())
    print(f"{len(files)} files, {n_labels} labels, {content} content links, {rare} more by rare content; "
          f"{len(size)} groups, {sum(v == 1 for v in size.values())} of one file, "
          f"largest {max(size.values(), default=0)}")
    write_csv(args.out, ["file", "label", "group", "group_size"],
              [[f, " - ".join(lab) if any(lab) else "", g, size[g]] for f, lab, g in zip(files, labels, group)])
    if args.links:
        write_links(args.links, files, links)


if __name__ == "__main__":
    main()
