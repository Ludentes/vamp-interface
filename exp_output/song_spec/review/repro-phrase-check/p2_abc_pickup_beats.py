"""Shows how music21 assigns beats (hence phrase_corpus.weight) to an ABC tune that starts with a pickup, and the weight of each Essen line's last note."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from music21 import converter
from scripts.music_spec import phrase_corpus as pc

tune = "X:1\nT:t\nM:3/4\nL:1/8\nK:G\nD2 | G2 G2 A2 | B4 G2 | A2 A2 B2 | G4 |]\n"
s = converter.parse(tune, format="abc")
for it in pc.merge_ties(s):
    n = it[3]
    if n.isNote:
        print(f"onset {it[0]:5.2f} {n.nameWithOctave:4s} beat {float(n.beat):.3f} weight {pc.weight(n)} measure {n.measureNumber}")
