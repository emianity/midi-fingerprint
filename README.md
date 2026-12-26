# midi-fingerprint

Find the MIDI files that hold the same composition, and give each composition a group number.

Titles are not enough for this. In MAESTRO v3.0.0, for example, one Chopin étude is listed both as "Etude Op. 25
No. 11" and as "Etude Op. 25 No. 11 in A Minor". midi-fingerprint also compares the notes: it reduces every file to the
set of its pitch 8-grams and links files that share enough of them.

It only groups. It does not change, copy or create MIDI files, and it does not build or split datasets. Its output is a
table that you can use for that, for example to keep every composition within one part of a train/test split.

```
midi_fingerprint.py                     the method and the command line
tests/test_midi_fingerprint.py          checks on synthetic pieces
```

## Installation

```bash
pip install midi-fingerprint            # numpy, scipy, pretty_midi
```

From a clone of this repository, use `pip install .` instead, or `pip install -e ".[test]"` to run the tests with
`python -m pytest tests`. The script also runs without installing: `pip install -r requirements.txt`, then
`python midi_fingerprint.py ...`. Python 3.10 or later.

## Quick start

```bash
midi-fingerprint maestro-v3.0.0/maestro-v3.0.0.csv --out groups.csv --links links.csv
```

The input is a metadata CSV or a folder.

- **CSV.** `--file_column` names the column with the file names (default `midi_filename`), which are relative to the
  CSV's folder or to `--root`. `--label_columns` names the columns that together identify a composition (default
  `canonical_composer canonical_title`). The defaults are those of MAESTRO's CSV. Give `--label_columns` without a
  value to compare the notes only.
- **Folder.** Searched recursively for `.mid` and `.midi`. There are no labels, so only the notes are compared.

`--out` gets one row per file: `file`, `label`, `group` and `group_size`. `--links` gets every pair linked by content,
with its shared 8-grams and the rule that linked it; look through it before you rely on a grouping of new data. Files
that are missing or cannot be read are reported and left out.

## Method

**Fingerprint.** Notes are sorted by onset. An onset at most 35 ms after the one before it belongs to the same chord,
and the pitches of a chord are read from low to high, a repeated pitch once. The fingerprint is the set of distinct
8-grams of the resulting sequence of MIDI pitches. Timing, durations, velocities and drum tracks are not used.

**Links.** Two files are linked if at least one of these holds:

| Link | Condition | Options |
|---|---|---|
| Label | All label fields are equal. A missing field matches only a missing field; files with no label at all are not linked this way. | `--label_columns` |
| Content | At least 20 shared 8-grams, and at least 10% of the smaller fingerprint. | `--min_shared`, `--min_containment` |
| Rare content | At least 10 shared 8-grams that each occur in at most 5 files, and at least 2% of the smaller fingerprint. | `--min_rare_shared`, `--rare_files`, `--min_rare_containment` |

The smaller fingerprint is the reference because a file can hold one movement and another file the whole work. The
rare rule finds pairs with little in common, such as heavily varied performances, whose common part is too unusual to
be a scale or an arpeggio.

**Groups** are the connected components of the links: if A is linked to B and B to C, all three are one group.

## MAESTRO v3.0.0

| Grouping of the 1,276 performances | Groups |
|---|---|
| Composer and title | 854 |
| Composer, title and fingerprints | 390 |

- 185 of the 390 groups hold more than one title.
- Two performances with the same composer and title share a median of 42% of the smaller fingerprint. Two performances
  from different groups share at most 3.8%.
- As a check on the links: MAESTRO's authors keep every composition within one of its official splits, and none of the
  3,531 linked pairs crosses them.

This takes about 11 s with 20 processes. Grouping 32,522 Aria-MIDI performances takes about a minute with 40.

## From Python

```python
import midi_fingerprint as mf

files = ["a.mid", "b.mid", "c.mid"]
labels = [("Chopin", "Op. 25 No. 11"), ("Chopin", ""), ("", "")]       # "" is a missing field

fingerprints = [mf.fingerprint_file(f) for f in files]
links = mf.find_links(fingerprints)                # arrays a, b, shared, containment, content, rare, ...
group = mf.group_files(links, labels, files)       # one group number per file
```

`mf.fingerprint(onsets, pitches)` takes notes from any other source, with the onsets in seconds.

## Limits

- **Transposed copies are not found.** Fingerprints use absolute pitch.
- **Movements are separate** unless their labels are equal: two movements of one sonata have few note sequences in common.
- **Groups can chain.** A recital recording links every piece it contains, and in a large collection common patterns can
  join unrelated files into one big group. Check the largest groups.
- **The thresholds were chosen for solo piano performances** (MAESTRO, Aria-MIDI). For other music, check the links.
- "Rare" is counted within the files you give, so adding files can change the rare links.

## License

MIT License. No MIDI data is included.
