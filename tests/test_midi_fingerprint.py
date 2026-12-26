"""Checks on synthetic pieces: python -m pytest tests"""
import csv
import itertools
import subprocess
import sys

import numpy as np
import pretty_midi
import pytest

import midi_fingerprint as mf


def piece(seed, n=300, low=40, high=90):
    """(start, pitch) of n random notes, one every 0.2 s."""
    rng = np.random.default_rng(seed)
    return np.arange(n) * 0.2, rng.integers(low, high, n)


def save(path, start, pitch, drum=False):
    midi, inst = pretty_midi.PrettyMIDI(), pretty_midi.Instrument(0, is_drum=drum)
    inst.notes = [pretty_midi.Note(80, int(p), float(t), float(t) + 0.1) for t, p in zip(start, pitch)]
    midi.instruments.append(inst)
    path.parent.mkdir(parents=True, exist_ok=True)
    midi.write(str(path))


def unpack(gram):
    return tuple((int(gram) >> 7 * k) & 127 for k in range(mf.NGRAM))


def linked(fps, **kw):
    out = mf.find_links(fps, **kw)
    return set(zip(out["a"].tolist(), out["b"].tolist()))


def groups(fps, labels=None):
    files = [f"{i}.mid" for i in range(len(fps))]
    return mf.group_files(mf.find_links(fps), labels or [()] * len(fps), files).tolist()


# ---------------------------------------------------------------------------------------------------- fingerprint
def test_fingerprint_is_the_set_of_pitch_8_grams():
    pitch = [60, 62, 64, 65, 67, 69, 71, 72, 74]
    grams = {unpack(g) for g in mf.fingerprint(np.arange(9), pitch)}
    assert grams == {tuple(pitch[:8]), tuple(pitch[1:])}


def test_chords_are_read_bottom_to_top_and_repeated_pitches_kept_once():
    start = [0, 0.01, 0.02, 0.03, 1, 2, 3, 4, 5]
    a = mf.fingerprint(start, [67, 60, 64, 60, 70, 71, 72, 73, 74])
    assert [unpack(g) for g in a] == [(60, 64, 67, 70, 71, 72, 73, 74)]
    # a chord is chained: each onset is compared with the one before it
    b = mf.fingerprint([0, 0.03, 0.06, 1, 2, 3, 4, 5], [67, 64, 60, 70, 71, 72, 73, 74])
    assert a.tolist() == b.tolist()


def test_a_gap_above_35_ms_starts_a_new_chord():
    rest = [1, 2, 3, 4, 5, 6]
    assert unpack(mf.fingerprint([0, 0.034] + rest, [67, 60, 70, 71, 72, 73, 74, 75])[0])[:2] == (60, 67)
    assert unpack(mf.fingerprint([0, 0.036] + rest, [67, 60, 70, 71, 72, 73, 74, 75])[0])[:2] == (67, 60)


def test_short_files_have_an_empty_fingerprint():
    assert len(mf.fingerprint([], [])) == 0
    assert len(mf.fingerprint(np.arange(7), np.arange(60, 67))) == 0
    assert len(mf.fingerprint(np.zeros(9), [60] * 9)) == 0          # one chord with one pitch


def test_timing_does_not_matter_but_transposition_does():
    start, pitch = piece(0)
    rng = np.random.default_rng(1)
    a, b = mf.fingerprint(start, pitch), mf.fingerprint(start * 1.3 + rng.uniform(0, 0.05, len(start)), pitch)
    assert a.tolist() == b.tolist()
    assert linked([a, b]) == {(0, 1)}
    assert linked([a, mf.fingerprint(start, pitch + 1)]) == set()


# ---------------------------------------------------------------------------------------------------------- links
def test_links_match_a_brute_force_count():
    rng = np.random.default_rng(5)
    fps = [np.unique(rng.integers(0, 400, rng.integers(0, 160))).astype(np.uint64) for _ in range(40)]
    sets = [set(f.tolist()) for f in fps]
    kw = dict(min_shared=25, min_containment=0.3, rare_files=7, min_rare_shared=6, min_rare_containment=0.08)
    files_with = {g: sum(g in s for s in sets) for s in sets for g in s}
    want = {}
    for i, j in itertools.combinations(range(40), 2):
        both, small = sets[i] & sets[j], max(min(len(sets[i]), len(sets[j])), 1)
        rare = sum(files_with[g] <= 7 for g in both)
        content, rare_link = len(both) >= 25 and len(both) / small >= 0.3, rare >= 6 and rare / small >= 0.08
        if content or rare_link:
            want[i, j] = (len(both), rare, content, rare_link)
    out = mf.find_links(fps, **kw)
    got = {(a, b): (s, r, c, k) for a, b, s, r, c, k in zip(*(out[x].tolist() for x in (
        "a", "b", "shared", "rare_shared", "content", "rare")))}
    assert got == want
    assert {(c, k) for _, _, c, k in want.values()} == {(True, False), (False, True), (True, True)}


def test_rare_link_joins_what_the_content_link_misses():
    a, b = piece(0, 700), piece(1, 700)
    pitch = b[1].copy()
    pitch[:25] = a[1][:25]                                             # 18 8-grams in common: 2.6%
    fps = [mf.fingerprint(*a), mf.fingerprint(b[0], pitch)]
    out = mf.find_links(fps)
    assert (out["shared"].tolist(), out["content"].tolist(), out["rare"].tolist()) == ([18], [False], [True])
    # the same passage in 6 files is no longer rare
    many = []
    for s in range(6):
        t, p = piece(10 + s, 700)
        p[:25] = a[1][:25]
        many.append(mf.fingerprint(t, p))
    assert linked(many) == set()


def test_links_are_found_across_blocks_of_rows():
    # more files than one block of 2,000 rows, and every pair shares 10 common 8-grams: a candidate, but no link
    fps = [np.r_[0:10, 1000 + 200 * i:1190 + 200 * i].astype(np.uint64) for i in range(2100)]
    fps[2050], fps[2099] = fps[5], fps[2010]
    assert linked(fps) == {(5, 2050), (2010, 2099)}


def test_no_links_among_empty_or_unrelated_files():
    empty = np.zeros(0, np.uint64)
    assert linked([]) == linked([empty, empty]) == set()
    assert linked([mf.fingerprint(*piece(s)) for s in range(8)] + [empty]) == set()


# --------------------------------------------------------------------------------------------------------- groups
def test_groups_are_transitive_and_combine_labels_with_content():
    a, b, c, d = (mf.fingerprint(*piece(s)) for s in range(4))
    ab = np.union1d(a[:150], b[:150])                                  # shares half of a and half of b
    assert groups([a, ab, b, c]) == [1, 1, 1, 2]
    assert groups([a, b, c, d], [("X", "1"), ("X", "2"), ("X", "1"), ("X", "")]) == [2, 3, 2, 1]


def test_a_missing_field_matches_only_a_missing_field_and_no_label_matches_nothing():
    fps = [mf.fingerprint(*piece(s)) for s in range(6)]
    g = groups(fps, [("X", ""), ("X", ""), ("X", "1"), ("", ""), ("", ""), ("", "1")])
    assert g[0] == g[1] and len(set(g)) == 5


# --------------------------------------------------------------------------------------------------- command line
def run(*args):
    return subprocess.run([sys.executable, "-m", "midi_fingerprint", *map(str, args), "--procs", "2"],
                          capture_output=True, text=True)


def read(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


@pytest.fixture
def dataset(tmp_path):
    """8 compositions; number 0 has a second performance under another title."""
    rows = [[f"{s}.mid", "É. Composer", f"Piece {s}"] for s in range(8)] + [["0b.mid", "É. Composer", "Other title"]]
    for s in range(8):
        save(tmp_path / "data" / f"{s}.mid", *piece(s))
    t, p = piece(0)
    save(tmp_path / "data" / "0b.mid", t * 0.8 + 0.5, p)
    with open(tmp_path / "data" / "meta.csv", "w", encoding="utf-8", newline="") as f:
        csv.writer(f).writerows([["midi_filename", "canonical_composer", "canonical_title"], *rows])
    return tmp_path


def test_cli_groups_a_csv_and_a_folder_and_leaves_the_midi_files_alone(dataset):
    before = {p.name: p.read_bytes() for p in (dataset / "data").iterdir()}
    r = run(dataset / "data" / "meta.csv", "--out", dataset / "g.csv", "--links", dataset / "links.csv")
    assert r.returncode == 0, r.stderr
    rows = {x["file"]: x for x in read(dataset / "g.csv")}
    assert len(rows) == 9 and rows["0.mid"]["group"] == rows["0b.mid"]["group"] and rows["0.mid"]["group_size"] == "2"
    assert len({x["group"] for x in rows.values()}) == 8 and rows["1.mid"]["label"] == "É. Composer - Piece 1"
    link, = read(dataset / "links.csv")
    assert {link["file_a"], link["file_b"]} == {"0.mid", "0b.mid"} and link["rule"] == "both"
    r = run(dataset / "data", "--out", dataset / "f.csv")
    assert r.returncode == 0 and len({x["group"] for x in read(dataset / "f.csv")}) == 8
    assert before == {p.name: p.read_bytes() for p in (dataset / "data").iterdir()}


def test_cli_reports_problems(dataset):
    meta = dataset / "data" / "meta.csv"
    r = run(meta, "--label_columns", "nope", "--out", dataset / "g.csv")
    assert r.returncode != 0 and "no column nope" in r.stderr
    r = run(meta, "--root", dataset, "--out", dataset / "g.csv")
    assert r.returncode != 0 and "set --root" in r.stderr
    (dataset / "data" / "3.mid").write_bytes(b"not a midi file")
    (dataset / "data" / "4.mid").unlink()
    r = run(meta, "--out", dataset / "g.csv")
    assert r.returncode == 0 and "cannot be read: 3.mid" in r.stderr and "1 of 9 listed files do not exist" in r.stderr
    assert len(read(dataset / "g.csv")) == 7


def test_cli_fails_without_writing_when_there_is_nothing_to_group(tmp_path):
    out, meta = tmp_path / "g.csv", tmp_path / "meta.csv"
    out.write_text("earlier result")
    meta.write_text("midi_filename,canonical_composer,canonical_title\n")
    r = run(meta, "--out", out)
    assert r.returncode != 0 and "no data rows" in r.stderr and "Traceback" not in r.stderr
    (tmp_path / "bad.mid").write_bytes(b"not a midi file")
    meta.write_text("midi_filename,canonical_composer,canonical_title\nbad.mid,A,B\n")
    for source in (meta, tmp_path):
        r = run(source, "--out", out)
        assert r.returncode != 0 and "cannot be read: bad.mid" in r.stderr and "nothing written" in r.stderr
    assert out.read_text() == "earlier result"


def test_drum_tracks_are_left_out(tmp_path):
    save(tmp_path / "d.mid", *piece(0), drum=True)
    assert len(mf.fingerprint_file(str(tmp_path / "d.mid"))) == 0
