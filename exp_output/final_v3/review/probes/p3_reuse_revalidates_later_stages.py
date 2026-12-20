"""Probe: --reuse where an early stage is regenerated: is a later reused stage re-validated against the NEW
earlier artifacts? Reused harmony fails (broken cadence); the fake model answers a different harmony (Am in bar 1)
under which the reused skeleton (F4 over the 2nd chord) is no longer a chord tone. Expect skeleton reuse rejected."""
import copy
import json
import re
import sys
import tempfile
from pathlib import Path
REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests/music_spec"))
from scripts.music_spec import staged_run  # noqa: E402
from test_staged_v3 import PERIOD, _period_artifacts  # noqa: E402

d = Path(tempfile.mkdtemp())
lyr = d / "p.en.txt"
lyr.write_text("lang: en\n[verse]\n" + PERIOD, encoding="utf-8")
good = _period_artifacts()
reuse = copy.deepcopy(good)
reuse["harmony"]["lines"][1]["cadence"] = "HC"        # fails: line 2 ends on C
model = copy.deepcopy(good)
model["harmony"]["lines"] = [{"chords": "C Am | G", "cadence": "HC"}, {"chords": "C Am | G C", "cadence": "PAC"}]
model["skeleton"]["lines"] = [{"notes": "E4 E4 | D4"}, {"notes": "E4 E4 | D4 C4"}]
calls = []

def ask(text, log):
    st = re.search(r"Stage now: (\w+)", text).group(1).lower()
    calls.append(st)
    return "```json\n" + json.dumps(model[st]) + "\n```"
log = staged_run.run("en", "x", "", 2, ask=ask, lyrics=lyr, drafts_dir=d / "dr", out_dir=d / "o", reuse=reuse)
print("model calls:", calls)
print("reuse:", log.get("reuse"))
print("lead:", "lead" in log, log.get("failed_at"))
