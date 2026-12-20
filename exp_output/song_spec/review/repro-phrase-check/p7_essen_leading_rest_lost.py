"""Shows phrase_corpus.essen measuring rest_after = 0 for a line followed by a line that starts with a rest (the rest is lost from the breath)."""
import sys
import tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from music21 import corpus
from scripts.music_spec import phrase_corpus as pc
from scripts.music_spec.phrase_check import phrase_features

tune = "X:1\nT:t\nM:4/4\nL:1/4\nK:C\nE D C D | E E D2 |\nz D E D | C4 |]\n"
d = Path(tempfile.mkdtemp())
(d / "probe.abc").write_text(tune, encoding="latin-1")
corpus.getComposer = lambda name: [str(d / "probe.abc")]
song = next(pc.essen(None))
for p in song.phrases:
    print("rest_after", p.rest_after, phrase_features(song, p)["final_held_beats"])
print("expected rest_after for line 1: 1.0 (the z quarter rest), got", song.phrases[0].rest_after)
