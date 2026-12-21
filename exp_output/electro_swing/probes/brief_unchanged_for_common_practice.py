"""Probe (step 6): the staged_run brief for common practice is byte-identical before and after the electro-swing
brief changes. Runs the prompt builder of a given git revision and of the working tree on the same inputs.

Usage: python exp_output/electro_swing/probes/brief_unchanged_for_common_practice.py REV
"""
import importlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]


def prompts(root: Path) -> dict:
    sys.path.insert(0, str(root))
    for m in [k for k in sys.modules if k.startswith("scripts")]:
        del sys.modules[m]
    staged = importlib.import_module("scripts.music_spec.staged")
    run = importlib.import_module("scripts.music_spec.staged_run")
    run.HANDBOOK = REPO / "docs/research/2026-12-20-composing-process-handbook.md" if root == REPO else \
        root / "docs/research/2026-12-20-composing-process-handbook.md"
    lines = staged.facts(REPO / "data/song_spec/lyrics/umka.v3.en.txt")
    arts = json.loads((REPO / "exp_output/final_v3/staged/v3_en_c1f/artifacts.json").read_text())
    out = {st: run.prompt(st, lines, arts, "en", "", None) for st in staged.STAGES}
    sys.path.remove(str(root))
    return out


def main():
    rev = sys.argv[1]
    with tempfile.TemporaryDirectory() as td:
        subprocess.run(f"git archive {rev} scripts/music_spec docs/research/2026-12-20-composing-process-handbook.md"
                       f" | tar -x -C {td}", shell=True, check=True, cwd=REPO)
        old = prompts(Path(td))
    new = prompts(REPO)
    diff = [k for k in old if old[k] != new[k]]
    print("identical" if not diff else f"differ: {diff}")
    return 1 if diff else 0


if __name__ == "__main__":
    sys.exit(main())
