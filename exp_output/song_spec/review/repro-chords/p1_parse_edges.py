"""Probe 1: pitch-class sets and parsing edge cases of spec.parse_chord after 0e43b96.
Run: uv run --no-project --with pronouncing python exp_output/song_spec/review/repro-chords/p1_parse_edges.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from scripts.music_spec.spec import parse_chord, QUALITY_INTERVALS, QUALITY_ALIASES

N = "C C# D D# E F F# G G# A A# B".split()
def show(s):
    try:
        c = parse_chord(0, s)
        return f"{s!r:18} q={c.quality!r:14} iv={sorted(c.intervals)} root={c.root} bass={c.bass} triad={c.triad} dom={c.dominant}"
    except Exception as e:
        return f"{s!r:18} ERROR {type(e).__name__}: {e}"[:160]

cases = ["G9", "G11", "Gm11", "G13", "Gmaj13", "Gm13", "G7#5", "Gaug7", "G+7", "G7+5", "G7(#5)", "G+", "C6/9", "C69", "C6/9/E",
         "C6add9", "Cm7b5", "Cø", "Cø7", "Cm7(b5)", "Cm7-5", "G7alt", "Galt", "G7#9b13", "G7b9#9", "G7(b9, #11)", "G7( b9 , #11 )",
         "G7(b9,#11)", "Cmaj7(#11)", "Cmaj7#11", "Gsus", "Gsus4", "Gsus2", "G7sus", "Gb", "Gbm7", "Gb7b9", "Gbb", "G##", "Cbb7",
         "Bb13", "Bbadd9", "Cadd2", "Cadd11", "Cadd13", "Cadd#11", "C2", "C4", "Cm6/9", "Cmadd9", "C(add9)", "Cmaj9", "CΔ", "CΔ7",
         "C-", "C-7", "C-7b5", "Co", "Co7", "C°", "C°7", "Cdim9", "C7b13", "C9b5", "C9#5", "C9#11", "C13#11", "Cm7#5", "Cm9b5",
         "C7#11", "Cmaj7b5", "C7sus4b9", "C7b9sus4", "C(b9)", "Cb9", "C#9", "C#11", "Cb5", "C#5", "C11b9", "Cm11b5", "Cmaj7(9)",
         "C7(9)", "C7(13)", "C7/9", "C/E", "C/Fb", "Cmaj", "CM", "Cmin", "Cmi7", "CmM7", "CmMaj7", "Cm(maj7)", "C13b9#11",
         "C7(b9)(#11)", "C 7", "C7 ", "Cmaj7b9", "C5", "C7no3", "C6sus4", "Csus2sus4", "Cm7(11)", "C9sus", "C13sus", "C7sus2",
         "Cm(add9)", "C7b9b13", "Cdim(maj7)", "Cm7b5b9", "Cø9", "Cm9(maj7)", "CmM9", "Cmaj9#11", "Cm7add11", "C7#9#5", "C9+"]
for s in cases:
    print(show(s))
