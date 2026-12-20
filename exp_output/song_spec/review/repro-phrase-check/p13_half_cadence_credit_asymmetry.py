"""Shows final_stable giving a draft line ending on scale degree 2 over V credit (func 'D') while the same line in the Essen corpus (no chords, func None) counts as unstable; 17 % of Essen phrase endings are on 2 or 7."""
import json
import sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
from scripts.music_spec.phrase_check import Phrase, PNote, Song, phrase_features

s = Song("x", 0, False)
draft_like = Phrase([PNote(1, 64, 1, "T"), PNote(2, 62, 1, "D")], 1.0, 2.0)
essen_like = Phrase([PNote(1, 64, 1), PNote(2, 62, 1)], 1.0, 2.0)
print("draft (chords known): final_stable =", phrase_features(s, draft_like)["final_stable"])
print("essen (no chords):    final_stable =", phrase_features(s, essen_like)["final_stable"])
c = json.loads((REPO / "data/song_spec/phrase_corpus.json").read_text())
es = [f for x in c["songs"] if x["name"].startswith("essen") for f in x["phrase_features"]]
print(f"essen phrases ending on 2 or 7: {100*sum(f['final_degree'] in (2, 7) for f in es)/len(es):.1f} % (all counted unstable)")
