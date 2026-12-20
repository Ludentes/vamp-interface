"""Re-validate every staged artifacts.json under the current validators, on its own and on the other language's text;
and measure how much melody two drafts share (lines with identical rhythm and pitches)."""
import glob
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from scripts.music_spec import staged  # noqa: E402


def check(a, ver, lang):
    L = staged.facts(REPO / f"data/song_spec/lyrics/umka.{ver}.{lang}.txt")
    out = {}
    for st in staged.STAGES:
        try:
            out[st] = len(staged.VALIDATORS[st](L, a))
        except Exception as e:  # noqa: BLE001
            out[st] = f"err {e}"
    return out


def shared(a, b):
    ra, rb = a["rhythm"]["lines"], b["rhythm"]["lines"]
    pa, pb = a["surface"]["lines"], b["surface"]["lines"]
    same_p = sum(x["pitches"].split() == y["pitches"].split() for x, y in zip(pa, pb))
    same_r = sum(staged.parse_rhythm(x["rhythm"]) == staged.parse_rhythm(y["rhythm"]) for x, y in zip(ra, rb))
    same_h = a["harmony"] == b["harmony"]
    return same_r, same_p, same_h


arts = {}
for f in sorted(glob.glob(str(REPO / "exp_output/final_v3/staged/*/artifacts.json"))):
    n = Path(f).parent.name
    a = json.loads(Path(f).read_text())
    if "surface" not in a or "killed" in n:
        continue
    arts[n] = a
    ver, lang = n.split("_")[:2]
    other = "ru" if lang == "en" else "en"
    print(f"{n:14s} own {check(a, ver, lang)}  other({other}) {check(a, ver, other)}")
if len(sys.argv) > 2:
    a, b = arts[sys.argv[1]], arts[sys.argv[2]]
    print(sys.argv[1], sys.argv[2], "same rhythm lines, same pitch lines, same harmony:", shared(a, b))
