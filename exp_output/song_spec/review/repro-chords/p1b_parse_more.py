"""Probe 1b: more parse edge cases (maj11, +9, unbalanced parens, slash after alterations).
Run: uv run --no-project --with pronouncing python exp_output/song_spec/review/repro-chords/p1b_parse_more.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from scripts.music_spec.spec import parse_chord

def show(s):
    try:
        c = parse_chord(0, s)
        return f"{s!r:18} q={c.quality!r:14} iv={sorted(c.intervals)} root={c.root} bass={c.bass} triad={c.triad} dom={c.dominant}"
    except Exception as e:
        return f"{s!r:18} ERROR {type(e).__name__}: {str(e)[:60]}"
for s in ["Cmaj11", "CM11", "CΔ11", "Cmaj13", "Cmaj#11", "C+9", "Caug9", "C+7b9", "Caug(b9)", "G7(b9", "G7b9)", "G7()", "C7(,)",
          "C7(b9,,#11)", "Cø7b9", "Cmaj7#11/E", "C/9", "Cm6/9/Eb", "Csus9", "C7(#9,b13)/E", "Gmaj7(#11,13)", "C7913", "C7(5)",
          "C9(#5,b5)", "C7b5#5", "Cdim7b9", "C13(11)", "Cm13", "Cm(11)", "C(b9)", "Cm(maj9)", "C5/E", "C7(b13,13)", "C(#5)", "C(5)",
          "Cmaj7(b5)", "Cm(b5)", "C(b5)", "Cmb5"]:
    print(show(s))
