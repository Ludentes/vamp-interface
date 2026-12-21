"""Regression tests from the second review of the electro-swing fixes (exp_output/electro_swing/review/findings2.md).

Probe (review 2, Low): score_spec's cadence score still rejects a major tonic closing a minor key, which the
electro_swing stage validator accepts (fix report, *Nits*: "Minor keys still accept a major tonic"). A staged-valid
electro ending in Cm on C6 scores 0 for that cadence. Fails now.

Run: uv run --no-project --with pytest --with pronouncing --with numpy --with music21 python -I -m pytest \
    exp_output/electro_swing/review/probes2/test_minor_key_major_tonic_cadence.py -q
"""
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from scripts.music_spec import score_spec, staged  # noqa: E402
from test_electro_review import MINOR, es_harmony, spec_from_lead  # noqa: E402


def test_validator_accepts_a_major_tonic_in_a_minor_key(tmp_path):
    L, a = es_harmony(tmp_path, "Cm", MINOR + [("Cm | G7 C6", "PAC")])
    assert staged.validate_harmony(L, a) == []  # passes: the minor-key exception


def test_cadence_score_agrees_with_the_validator(tmp_path):
    body = "chords: Cm | G7 | {f}\nthe:Eb4:2 light:G4:2 is:Eb4:4 low:C4:16"
    minor_tonic = spec_from_lead(tmp_path, body.format(f="Cm"), key="Cm", style="electro_swing")
    major_tonic = spec_from_lead(tmp_path, body.format(f="C6"), key="Cm", style="electro_swing")
    cm = score_spec.harmony_scores(minor_tonic)["cadence"]
    c6 = score_spec.harmony_scores(major_tonic)["cadence"]
    assert cm == pytest.approx(1.0)
    assert c6 == pytest.approx(cm), (cm, c6)  # fails now: 1.0 vs 0.0


def _min_pushes_by_caps(*args):
    """The fixer's original min_pushes: one capped search per cap (exact, slow); the reference for the one-pass search."""
    if not staged.rhythm_feasible(*args):
        return None
    return next(m for m in range(sum(args[0]) + 1) if staged.rhythm_feasible(*args, m))


def test_min_pushes_one_pass_matches_the_capped_searches():
    import random
    rng = random.Random(7)
    checked = 0
    for _ in range(300):
        bars = rng.choice([1, 2])
        n = rng.randint(2, 4 * bars + 2)
        stressed = tuple(rng.random() < 0.4 for _ in range(n))
        args = (stressed, "4/4", bars, 3, 0.7, 0.3, (1.0, 0.5))
        assert staged.min_pushes(*args) == _min_pushes_by_caps(*args), stressed
        checked += 1
    assert checked == 300


def test_min_pushes_costs_at_most_twice_the_uncapped_search():
    """Review 2, Low: min_pushes ran one search per cap (17 s on this line against 2 s uncapped)."""
    import time
    from scripts.music_spec.styles import ELECTRO_SWING as ES
    pat = tuple(c == "/" for c in "////x//xx///x//xx/xx//")
    args = (pat, "4/4", 3, ES.syncopation.max_equal_run, ES.stress_on_beat, ES.syncopation.max_short_share, tuple(ES.syncopation.push_offsets))
    t = time.perf_counter()
    assert staged.rhythm_feasible(*args)
    base = time.perf_counter() - t
    t = time.perf_counter()
    m = staged.min_pushes(*args)
    cost = time.perf_counter() - t
    assert m == 3
    assert cost <= 2 * base + 1.0, f"min_pushes {cost:.1f} s vs uncapped search {base:.1f} s"
