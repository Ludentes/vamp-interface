"""Regression snapshot for the style refactor (electro-swing design, *Testing*: "Regression first").

Runs every stage validator on every committed staged-artifact set (exp_output/song_spec/staged/*,
exp_output/final_v3/staged/*: artifacts.json and r1_artifacts.json), and score_spec + phrase_check on every
committed draft (data/song_spec/drafts/**/*.abc). Writes the violation lists and score numbers, so a refactor that
must not change common-practice behaviour can be checked to the last digit.

Also snapshots rhythm_feasible over a fixed grid of stress patterns (the plan stage's search), because the push
rule changes that search.

Usage:
    python -m scripts.music_spec.style_regression            # compare with the snapshot, exit 1 on a difference
    python -m scripts.music_spec.style_regression --write    # (re)write the snapshot
"""
from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import sys
from pathlib import Path

from . import phrase_check, score_spec, staged
from .spec import load_draft

REPO = Path(__file__).resolve().parents[2]
SNAP_DIR = REPO / "tests/music_spec/snapshots"
ARTIFACT_ROOTS = ("exp_output/song_spec/staged", "exp_output/final_v3/staged")


def tracked(pattern_dirs: tuple[str, ...], suffixes: tuple[str, ...]) -> list[Path]:
    """Files under these dirs that git tracks (so the snapshot does not depend on local scratch output)."""
    out = subprocess.run(["git", "ls-files", *pattern_dirs], cwd=REPO, capture_output=True, text=True,
                         check=True).stdout.split()
    return sorted(REPO / p for p in out if p.endswith(suffixes))


def artifact_sets() -> list[Path]:
    return [p for p in tracked(ARTIFACT_ROOTS, ("artifacts.json",))]


def lyrics_for(art: Path) -> Path:
    """From the run's log.json; a run without one (ru_S1_prereview) used the default lyrics of its language."""
    log_path = art.parent / "log.json"
    log = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else \
        {"lang": art.parent.name.split("_")[0]}
    rel = log.get("lyrics") or f"data/song_spec/lyrics/umka.{log['lang']}.txt"
    return REPO / rel


def validate_set(art: Path) -> dict:
    a = json.loads(art.read_text(encoding="utf-8"))
    try:
        lines = staged.facts(lyrics_for(art))
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}
    out = {}
    for stage in staged.STAGES:
        if stage not in a:
            continue
        try:
            out[stage] = staged.VALIDATORS[stage](lines, a)
        except Exception as e:  # noqa: BLE001  an exception is behaviour too
            out[stage] = f"raised {type(e).__name__}: {e}"
    return out


def draft_scores(abc: Path) -> dict:
    out = {}
    try:
        spec = load_draft(abc)
        out["score_spec"] = score_spec.score(spec)
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}
    try:
        cal = phrase_check.load_calibration()
        r = phrase_check.check(phrase_check.from_spec(spec, abc.stem), cal)
        r["findings"] += phrase_check.rests_inside_words(spec)
        out["phrase_check"] = r
    except Exception as e:  # noqa: BLE001
        out["phrase_check"] = f"raised {type(e).__name__}: {e}"
    return out


def feasibility_grid() -> dict:
    """rhythm_feasible over short stress patterns, meters and bar counts (common practice)."""
    st = staged.COMMON_PRACTICE
    out = {}
    for n in range(3, 9):
        for bits in itertools.product((False, True), repeat=n):
            if not any(bits):
                continue
            pat = "".join("/" if b else "x" for b in bits)
            for meter in ("4/4", "3/4", "6/8"):
                for bars in (1, 2):
                    out[f"{pat} {meter} {bars}"] = staged.rhythm_feasible(
                        tuple(bits), meter, bars, st.max_equal_run, st.stress_on_beat, st.max_short_share)
    return out


def snapshot() -> dict[str, dict]:
    validators = {str(p.relative_to(REPO)): validate_set(p) for p in artifact_sets()}
    drafts = {str(p.relative_to(REPO)): draft_scores(p) for p in tracked(("data/song_spec/drafts",), (".abc",))}
    return {"validators": validators, "drafts": drafts, "feasibility": feasibility_grid()}


def dump(x) -> str:
    return json.dumps(x, ensure_ascii=False, indent=1, sort_keys=True, default=str) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    snap = snapshot()
    if a.write:
        SNAP_DIR.mkdir(parents=True, exist_ok=True)
        for k, v in snap.items():
            (SNAP_DIR / f"style_regression_{k}.json").write_text(dump(v), encoding="utf-8")
        print("written", {k: len(v) for k, v in snap.items()})
        return 0
    bad = [k for k, v in snap.items()
           if (SNAP_DIR / f"style_regression_{k}.json").read_text(encoding="utf-8") != dump(v)]
    print("differs:" if bad else "identical", bad or "")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
