"""scripts/music_symbolic/guide.py for a swung build (scripts/swing_tempo.py): guide.py's sung_notes maps breath
onsets to seconds with the flat 60/bpm (its docstring: "the build is --tempo flat"), so off-beat breaths are missed
in a swung build and counted as sung notes. This wrapper swaps in the build's own tempo map for that lookup and
otherwise runs guide.py unchanged (same arguments). Drums are on beats, which the swing map does not move.
Usage: python guide_swing.py BUILD_DIR NAME OUT_DIR --acc electro"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
from scripts.music_symbolic import guide as G, tempo  # noqa: E402

build = Path(sys.argv[1]).resolve()
f = tempo.q_to_sec_fn([tuple(x) for x in json.loads((build / "logs/tempo.json").read_text())["tempo_map"]])


def sung_notes(notes, score):
    breaths = [f(x["onset_q"]) for x in score["vocal"] if x["kind"] == "breath"]
    return [n for n in notes if not any(abs(n[0] - b) < 0.02 for b in breaths)]


G.sung_notes = sung_notes
G.main()
