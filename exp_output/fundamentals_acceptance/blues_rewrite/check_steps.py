"""The step files parse with the playground's run_record: every field present in both languages, equal alternatives.
Usage (repo root): .venv-music/bin/python exp_output/fundamentals_acceptance/blues_rewrite/check_steps.py"""
import sys, tempfile, warnings, json
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parents[2]))
from playground.pipeline.run_record import write_run  # noqa: E402
warnings.simplefilter("error")
with tempfile.TemporaryDirectory() as t:
    run = json.loads(write_run(Path(t), {"title": "blues v2"}, HERE / "steps", {}).read_text())
for s in run["steps"]:
    pairs = [s["title"], s["chosen"], s["why"]] + [x for a in s["alternatives"] for x in (a["what"], a["effect"])]
    assert s["alternatives"] and all(p["en"] and p["ru"] and p["en"] != p["ru"] for p in pairs), s["id"]
    print(s["id"], "ok,", len(s["alternatives"]), "alternatives:", " / ".join(a["what"]["en"][:45] for a in s["alternatives"]))
