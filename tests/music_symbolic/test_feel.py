"""feel: the swing/shuffle timing map and the laid-back offset (composer-fundamentals design, *Feel*; plan Task 35).

Run: /home/newub/w/vamp-interface/.venv-music/bin/python -I -m pytest tests/music_symbolic/test_feel.py -q
"""
import sys
from fractions import Fraction as F
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.music_spec.meter import Metre  # noqa: E402
from scripts.music_spec.styles import STYLES  # noqa: E402
from scripts.music_symbolic import feel  # noqa: E402
from scripts.music_symbolic.feel import Feel  # noqa: E402

M44 = Metre("4/4")
BARS_44 = [(0.0, 4.0, (4, 4)), (4.0, 4.0, (4, 4))]


def test_half_beat_goes_to_two_thirds_at_two_to_one():
    assert feel.apply(Feel("swing", 2.0), F(1, 2), M44) == pytest.approx(2 / 3)
    assert feel.apply(Feel("swing", 2.0), F(5, 2), M44) == pytest.approx(2 + 2 / 3)


def test_straight_is_the_identity():
    for k in range(0, 4 * 48 + 1):
        assert feel.apply(Feel("straight"), F(k, 48), M44) == pytest.approx(k / 48)


@pytest.mark.parametrize("ratio", [1.2, 1.5, 2.0, 3.0])
def test_monotone_on_a_48th_grid(ratio):
    ys = [feel.apply(Feel("swing", ratio), F(k, 48), M44) for k in range(0, 4 * 48 + 1)]
    assert all(b > a for a, b in zip(ys, ys[1:]))


@pytest.mark.parametrize("ratio", [1.5, 2.0, 3.0])
def test_beat_boundaries_fixed(ratio):
    f = Feel("swing", ratio)
    assert feel.apply(f, F(0), M44) == 0          # the downbeat never moves
    for b in range(1, 5):
        assert feel.apply(f, F(b), M44) == pytest.approx(b)


def test_a_push_held_over_the_barline_stays_before_it():
    """A push on the and of 4 (7/2) held over the next downbeat: still before that downbeat, after beat 4."""
    y = feel.apply(Feel("swing", 2.0), F(7, 2), M44)
    assert 3 < y < 4
    (on, end), = feel.apply_events(Feel("swing", 2.0), [(3.5, 4.5)], BARS_44, 120)
    assert 3 < on < 4 < end and on == pytest.approx(3 + 2 / 3) and end == pytest.approx(4 + 2 / 3)


def test_shuffle_is_two_to_one_in_four_four_identity_in_twelve_eight():
    assert feel.apply(Feel("shuffle"), F(1, 2), M44) == pytest.approx(2 / 3)
    m128 = Metre("12/8")
    for k in range(0, 6 * 12 + 1):
        assert feel.apply(Feel("shuffle"), F(k, 12), m128) == pytest.approx(k / 12)


def test_swing_ratio_for_tempo():
    assert feel.swing_ratio_for(60) == pytest.approx(2.0) == feel.swing_ratio_for(100)
    assert feel.swing_ratio_for(240) == pytest.approx(1.2) == feel.swing_ratio_for(300)
    assert feel.swing_ratio_for(170) == pytest.approx(1.6)
    rs = [feel.swing_ratio_for(b) for b in range(60, 301, 5)]
    assert all(b <= a for a, b in zip(rs, rs[1:]))


def test_feel_for_style():
    assert feel.feel_for(STYLES["blues"]) == Feel("shuffle", 2.0)
    assert feel.feel_for(STYLES["jazz_standard"]) == Feel("swing", None)
    assert feel.feel_for(STYLES["modal_soul_jazz"]) == Feel("straight")
    assert feel.feel_for("common_practice") == Feel("straight")


def test_apply_events_resolves_the_ratio_from_bpm_and_adds_laid_back():
    (on, end), = feel.apply_events(Feel("swing"), [(0.5, 1.0)], BARS_44, 240)       # 1.2 at 240 bpm
    assert on == pytest.approx(1.2 / 2.2) and end == pytest.approx(1.0)
    (on, end), = feel.apply_events(Feel("straight", laid_back_ms=25.0), [(1.0, 2.0)], BARS_44, 120)
    assert on == pytest.approx(1.05) and end == pytest.approx(2.05)                # 25 ms = 0.05 q at 120 bpm


def test_apply_events_past_the_last_bar_is_unchanged():
    (on, end), = feel.apply_events(Feel("swing", 2.0), [(8.5, 9.0)], BARS_44, 120)
    assert (on, end) == (8.5, 9.0)
