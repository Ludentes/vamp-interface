"""Probe (review 2, Low, performance): min_pushes re-runs the rhythm search once per candidate cap (0, 1, ... m),
and every infeasible cap is an exhaustive search with the push count added to the memo key. On a long, dense
line validate_plan now costs several times what the uncapped feasibility search costs. Real lyrics (umka, silent
night: 418 line/bar cases) take under 0.2 s each, so this only bites patter-like lines. Fails now.

Measured on this machine (electro_swing, 4/4): '////x//xx///x//xx/xx//' in 3 bars: uncapped 2.0 s, min_pushes
17 s (caps 0, 1, 2 infeasible, 3 feasible). '///xx//xxxx////x/xx/xx/////x' in 4 bars: uncapped 4.9 s, min_pushes
26 s. validate_plan sums this over every line on every plan attempt.

Run: uv run --no-project --with pytest --with pronouncing --with numpy --with music21 python -I -m pytest \
    exp_output/electro_swing/review/probes2/test_min_pushes_cost.py -q
"""
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))

from scripts.music_spec import staged  # noqa: E402
from scripts.music_spec.styles import ELECTRO_SWING as ES  # noqa: E402


def test_min_pushes_costs_at_most_twice_the_uncapped_search():
    pat = tuple(c == "/" for c in "////x//xx///x//xx/xx//")
    args = (pat, "4/4", 3, ES.max_equal_run, ES.stress_on_beat, ES.max_short_share, tuple(ES.push_offsets))
    staged.rhythm_feasible.cache_clear()
    t = time.perf_counter()
    assert staged.rhythm_feasible(*args)
    base = time.perf_counter() - t
    staged.rhythm_feasible.cache_clear()
    t = time.perf_counter()
    m = staged.min_pushes(*args)
    cost = time.perf_counter() - t
    assert m == 3
    assert cost <= 2 * base + 1.0, f"min_pushes {cost:.1f} s vs uncapped search {base:.1f} s"
