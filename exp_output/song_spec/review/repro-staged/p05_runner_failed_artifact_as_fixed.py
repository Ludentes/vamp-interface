"""Probe: staged_run.run() stores a failed answer in artifacts[stage] before validating, and prompt() lists
every stage present in artifacts under 'EARLIER STAGES (fixed, build on them)'. So a retry prompt presents the
rejected answer as fixed; if the retry is unparsable, the stale first answer stays in artifacts and is shown
again. Also: a final failure writes the rejected artifact into artifacts.json with no marker."""
import json
import tempfile
from pathlib import Path
from _common import staged, GOOD, PERIOD
from scripts.music_spec import staged_run

tmp = Path(tempfile.mkdtemp(prefix="staged_run_probe_"))
(tmp / "data/song_spec/lyrics").mkdir(parents=True)
(tmp / "data/song_spec/lyrics/umka.en.txt").write_text(PERIOD, encoding="utf-8")
staged_run.OUT, staged_run.DRAFTS, staged_run.REPO = tmp / "out", tmp / "drafts", tmp
prompts = []


def fake(text, log):
    prompts.append(text)
    stage = text.split("Stage now: ")[1].split(".")[0].lower()
    ans = json.loads(json.dumps(GOOD[stage]))
    if stage == "harmony":
        n = sum("Stage now: HARMONY" in p for p in prompts)
        if n == 1:
            ans["lines"][0]["chords"] = "C F | C"         # rejected: no open ending
        elif n == 2:
            return "sorry, no json here"                  # retry unparsable
    return "```json\n" + json.dumps(ans) + "\n```\n"


log = staged_run.run("en", "p05", "", 3, ask=fake)
h = [p for p in prompts if "Stage now: HARMONY" in p]
for k, p in enumerate(h[1:], start=2):
    earlier = p.split("EARLIER STAGES (fixed, build on them):\n")[1].split("\n\nTHEORY")[0]
    print(f"harmony attempt {k}: 'harmony' listed as a FIXED earlier stage? {'\"harmony\"' in earlier};"
          f" contains rejected 'C F | C'? {'C F | C' in earlier}")
print("log:", json.dumps(log["stages"]["harmony"]))
