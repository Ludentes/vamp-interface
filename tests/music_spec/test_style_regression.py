"""Regression snapshot for the style refactor: every stage validator on every committed staged-artifact set, and
score_spec + phrase_check on every committed draft, must give exactly what they gave before the refactor
(electro-swing design, *Testing*). Regenerate only when a change to common-practice behaviour is intended:
    python -m scripts.music_spec.style_regression --write

Run: uv run --no-project --with pytest --with pronouncing --with numpy python -I -m pytest tests/music_spec -q
"""
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.music_spec import style_regression as R  # noqa: E402


@pytest.fixture(scope="module")
def snap():
    return R.snapshot()


@pytest.mark.parametrize("part", ["validators", "drafts", "feasibility"])
def test_snapshot_identical(snap, part):
    want = (R.SNAP_DIR / f"style_regression_{part}.json").read_text(encoding="utf-8")
    got = R.dump(snap[part])
    if got != want:
        import json
        w, g = json.loads(want), json.loads(got)
        diff = [k for k in sorted(set(w) | set(g)) if w.get(k) != g.get(k)]
        pytest.fail(f"{part}: {len(diff)} entries differ, e.g. {diff[:5]}")


def test_snapshot_covers_the_committed_sets(snap):
    assert len(snap["validators"]) >= 30
    assert any("umka_v3b" in k or "v3b_" in k for k in snap["validators"])
    assert any("umka_v3/" in k for k in snap["drafts"])


def test_snapshot_covers_electro_swing(snap):
    assert any(k.startswith("exp_output/electro_swing/acceptance/staged/") for k in snap["validators"])
    assert sum(k.startswith("exp_output/electro_swing/acceptance/drafts/") for k in snap["drafts"]) == 3
    assert sum("drafts/umka_v3/" in k for k in snap["drafts"]) == 10


def test_diff_lists_changed_added_removed():
    old = {"drafts": {"a": {"x": 1, "y": [1]}, "gone": {}}}
    new = {"drafts": {"a": {"x": 2, "y": [1]}, "new": {}}}
    out = R.diff(old, new)
    assert "drafts a x: 1 -> 2" in out and "drafts gone: removed" in out and "drafts new: added" in out
    assert len(out) == 3


def _draft(pass_, g3, chord_fit):
    return {"score_spec": {"pass": pass_, "gates": {"G0_parse": None, "G3_key": g3},
                           "means": {"harmony": 0.8, "melody": 0.9},
                           "scores": {"harmony": {"chord_tone_fit": chord_fit, "cadence": 1.0}}}}


def test_verdict_table_rows():
    """Task 17: one row per guard-set draft; a changed score shown as old -> new."""
    names = [f"d{i}.abc" for i in range(13)]
    old = {"drafts": {n: _draft(True, None, 0.5) for n in names}}
    new = {"drafts": {n: _draft(True, None, 0.5) for n in names}}
    new["drafts"]["d0.abc"] = _draft(True, None, 0.7)
    new["drafts"]["d1.abc"] = _draft(False, "G3 56%", 0.5)
    table = R.verdict_table(old, new, names)
    rows = table.splitlines()[2:]
    assert len(rows) == 13
    assert "harmony.chord_tone_fit 0.50 → 0.70" in rows[0]
    assert "yes" in rows[1] and "no" in rows[1] and "G3_key" in rows[1]
