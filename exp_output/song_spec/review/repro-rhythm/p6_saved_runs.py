"""p6: re-validate the saved staged runs' rhythm with the new checks (the commit says both are caught), and list
what the equal-run count would be if a rest ended a run.

Run from the repo root: uv run --no-project --with pronouncing python -I exp_output/song_spec/review/repro-rhythm/p6_saved_runs.py
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
from scripts.music_spec import staged  # noqa: E402

RUNS = REPO / "exp_output/song_spec/staged"


def runs(row, rest_breaks):
    best = run = 0
    prev = None
    for t, d, kind, _ in row:
        if kind == "~":
            if rest_breaks:
                prev, run = None, 0
            continue
        run = run + 1 if prev is not None and abs(prev - d) < 1e-6 else 1
        prev, best = d, max(best, run)
    return best


for art in sorted(RUNS.glob("*/*artifacts.json")):
    a = json.loads(art.read_text(encoding="utf-8"))
    if "rhythm" not in a:
        continue
    lang = "en" if art.parent.name.startswith("en") else "ru"
    L = staged.facts(REPO / f"data/song_spec/lyrics/umka.{lang}.txt")
    v = staged.validate_rhythm(L, a)
    new = [x for x in v if "same length" in x or "skeleton cannot" in x]
    rows = staged.rhythm_slots(L, a)
    print(f"{art.relative_to(RUNS)}: {len(v)} violations, {len(new)} from the new checks")
    for x in new:
        print("    ", x)
    print("     longest equal runs (rests skipped / rests break):",
          [runs(r, False) for r in rows], [runs(r, True) for r in rows])
