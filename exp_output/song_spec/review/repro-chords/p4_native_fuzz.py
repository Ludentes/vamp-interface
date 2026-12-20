"""Probe 4: native_symbol over every table quality, alias and a set of alteration forms x 35 root spellings x slash basses.
Checks: abc_native.CHORD accepts it; idempotent; same root/bass; same triad label as the full chord; prints the mapping table.
Run: uv run --no-project --with pronouncing python exp_output/song_spec/review/repro-chords/p4_native_fuzz.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from scripts.music_spec import abc_native
from scripts.music_spec.spec import QUALITY_ALIASES, QUALITY_INTERVALS, native_symbol, parse_chord

ALTS = ["7b9", "7#9", "7#11", "7b13", "13b9", "13#11", "9#11", "7(b9,#11)", "maj7(#11)", "m7(b5)", "7#9b13", "m9b5",
        "7#5b9", "maj9#11", "m11b5", "(b9)", "m(11)", "7sus4b9", "11b9", "aug(9)", "maj11", "M11", "+9", "dim9", "dim7b9", "ø9",
        "6(9)", "m6(9)", "(#5)", "(b5)", "m(b5)", "5(b7)" ]
quals = sorted(set(QUALITY_INTERVALS) | set(QUALITY_ALIASES) | set(ALTS))
roots = [l + a for l in "ABCDEFG" for a in ("", "b", "#", "bb", "##")]
bad, table, n = [], {}, 0
for q in quals:
    for r in roots:
        for b in ("", "/E", "/Bb", "/F##", "/Cbb"):
            s = r + q + b
            try:
                full = parse_chord(0, s)
            except Exception as e:
                if r == "C" and not b:
                    table[q] = f"PARSE ERROR {type(e).__name__}"
                continue
            n += 1
            try:
                nat = native_symbol(s)
            except Exception as e:
                bad.append((s, f"native_symbol raised {e!r}"))
                continue
            if not abc_native.CHORD.fullmatch(nat):
                bad.append((s, f"CHORD rejects {nat!r}"))
                continue
            if native_symbol(nat) != nat:
                bad.append((s, f"not idempotent {nat!r}->{native_symbol(nat)!r}"))
            c = parse_chord(0, nat)
            if (c.root, c.bass, c.triad) != (full.root, full.bass, full.triad):
                bad.append((s, f"root/bass/triad changed {nat!r}: {(full.root, full.bass, full.triad)} -> {(c.root, c.bass, c.triad)}"))
            if r == "C" and not b:
                lost = sorted(full.intervals - c.intervals); added = sorted(c.intervals - full.intervals)
                table[q] = f"C{q} -> {nat}  lost={lost} added={added}"
print(n, "symbols checked;", len(bad), "problems")
for x in bad[:40]:
    print("  BAD", x)
print("\nmapping at root C:")
for q in quals:
    print("  ", table.get(q, "?"))
