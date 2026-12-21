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


@pytest.mark.parametrize("bpm,ratio", [(55, 1.0), (70, 1.0), (80, 1.0), (90, 1.25), (100, 1.5), (120, 1.46),
                                       (150, 1.4), (200, 1.3), (240, 1.3), (300, 1.3)])
def test_swing_ratio_for_tempo(bpm, ratio):
    """The jazz-style report's numbers (report.md lines 402-403; slice-4 fix round 1 ruling): no 2:1 eighths in a
    55-80 bpm ballad (straight), the vocal band 1.3-1.5 over 100-200 bpm, ~1.3 when fast."""
    assert feel.swing_ratio_for(bpm) == pytest.approx(ratio)


def test_swing_ratio_never_two_to_one_and_inside_the_vocal_band():
    for b in range(40, 320):
        r = feel.swing_ratio_for(b)
        assert 1.0 <= r <= 1.5
        if 100 <= b <= 200:
            assert 1.3 <= r <= 1.5


@pytest.mark.parametrize("bpm", [60, 90, 120, 180, 260])
def test_curve_keeps_the_map_monotone(bpm):
    f = feel.resolved(Feel("swing"), bpm)
    ys = [feel.apply(f, F(k, 48), M44) for k in range(0, 4 * 48 + 1)]
    assert all(b > a for a, b in zip(ys, ys[1:]))


def test_feel_for_style():
    assert feel.feel_for(STYLES["blues"]) == Feel("shuffle", 2.0)
    assert feel.feel_for(STYLES["jazz_standard"]) == Feel("swing", None, 20.0)     # report line 404: laid back
    assert feel.feel_for(STYLES["modal_soul_jazz"]) == Feel("straight")
    assert feel.feel_for("common_practice") == Feel("straight")


def test_apply_events_resolves_the_ratio_from_bpm_and_adds_laid_back():
    (on, end), = feel.apply_events(Feel("swing"), [(0.5, 1.0)], BARS_44, 240)       # 1.3 at 240 bpm
    assert on == pytest.approx(1.3 / 2.3) and end == pytest.approx(1.0)
    (on, end), = feel.apply_events(Feel("swing"), [(0.5, 1.0)], BARS_44, 70)        # a ballad: straight
    assert (on, end) == (0.5, 1.0)
    (on, end), = feel.apply_events(Feel("straight", laid_back_ms=25.0), [(1.0, 2.0)], BARS_44, 120)
    assert on == pytest.approx(1.05) and end == pytest.approx(2.05)                # 25 ms = 0.05 q at 120 bpm


def test_apply_events_past_the_last_bar_is_unchanged():
    (on, end), = feel.apply_events(Feel("swing", 2.0), [(8.5, 9.0)], BARS_44, 120)
    assert (on, end) == (8.5, 9.0)


def test_vocal_laid_back_band_on_time():
    """jazz_standard: the vocal 20 ms behind (at 120 bpm 0.04 quarter), the band's parts_feel on the grid."""
    f = feel.feel_for(STYLES["jazz_standard"])
    (on, _), = feel.apply_events(f, [(1.0, 2.0)], BARS_44, 120)
    assert on == pytest.approx(1.04)
    (on, _), = feel.apply_events(feel.parts_feel(f), [(1.0, 2.0)], BARS_44, 120)
    assert on == pytest.approx(1.0)


# ---------------------------------------------------------------- final review I3: written triplets stay put
@pytest.mark.parametrize("fl", [Feel("shuffle", 2.0), Feel("swing", 1.5), Feel("swing")])
def test_triplet_positions_stay_put_and_eighths_still_move(fl):
    """A triplet eighth at 1/3 and 2/3 of a beat is not moved by the swing or shuffle; a straight eighth in another
    beat still swings; the onsets stay in order (monotone)."""
    trip = [(1 + 0.0, 1 + 1 / 3), (1 + 1 / 3, 1 + 2 / 3), (1 + 2 / 3, 2.0)]        # beat 2: a triplet
    eighths = [(2.0, 2.5), (2.5, 3.0)]                                               # beat 3: two eighths
    out = feel.apply_events(fl, trip + eighths, BARS_44, 120)
    assert [round(x, 9) for ev in out[:3] for x in ev] == [round(x, 9) for ev in trip for x in ev]
    r = feel.resolved(fl, 120).ratio
    assert out[3][1] == pytest.approx(2 + r / (1 + r)) and out[3][1] > 2.5
    ons = [o for o, _ in out]
    assert ons == sorted(ons) and all(a <= b for a, b in out)


def test_triplet_quarters_stay_put():
    trip = [(0.0, 2 / 3), (2 / 3, 4 / 3), (4 / 3, 2.0)]                               # triplet quarters over two beats
    out = feel.apply_events(Feel("shuffle", 2.0), trip, BARS_44, 80)
    assert [round(x, 9) for ev in out for x in ev] == [round(x, 9) for ev in trip for x in ev]


def test_a_beat_mixing_a_sixteenth_and_a_triplet_stays_ordered():
    ev = [(0.0, 0.25), (0.25, 1 / 3), (1 / 3, 0.5), (0.5, 1.0)]
    out = feel.apply_events(Feel("shuffle", 2.0), ev, BARS_44, 80)
    assert out == [pytest.approx(e) for e in ev]                                      # that beat is left straight
