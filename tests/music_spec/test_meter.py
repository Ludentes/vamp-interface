"""meter.Metre: weights on our five-level scale by rule, checked against music21's beatStrength (composer-fundamentals
design, *Interface of `meter`*; plan Task 18)."""
from fractions import Fraction as F

import pytest

from scripts.music_spec.meter import Metre, hyper_weight, m21_beat_strengths

OLD = ("2/4", "3/4", "4/4", "6/8", "12/8")
LEGACY = ("1/4", "2/8", "3/8", "4/8", "5/8", "7/8", "9/8")       # the yue2 drafts' meters and their neighbours
GROUPED = (("5/4", "3+2"), ("5/4", "2+3"), ("7/8", "2+2+3"), ("7/8", "3+2+2"), ("7/4", "4+3"), ("9/8", "2+2+2+3"))
ALL_METERS = tuple((ts, None) for ts in OLD) + GROUPED
STRICT = tuple((ts, None) for ts in OLD) + (("5/4", "3+2"), ("5/4", "2+3"))

# Today's Spec.metric_weight (before Task 19 removed its body) on the 1/12-quarter grid, one letter per grid point
# k/12 from the bar start: D downbeat 1, M mid-bar 0.75, B beat 0.5, d division 0.25, s 0.125. Generated once by
# exp_output/composer_fundamentals_build/scratch/t18_old_grids.py at f83a9d5e and pasted; not computed at test time.
_CODE = {"D": 1.0, "M": 0.75, "B": 0.5, "d": 0.25, "s": 0.125}
_OLD_TEXT = {
    "2/4": "DsssssdsssssBsssssdsssss",
    "3/4": "DsssssdsssssBsssssdsssssBsssssdsssss",
    "4/4": "DsssssdsssssBsssssdsssssMsssssdsssssBsssssdsssss",
    "6/8": "DsssssdsssssdsssssBsssssdsssssdsssss",
    "12/8": "DsssssdsssssdsssssBsssssdsssssdsssssMsssssdsssssdsssssBsssssdsssssdsssss",
    "1/4": "Dsssssdsssss",
    "2/8": "DssdssBssdss",
    "3/8": "Dsssssdsssssdsssss",
    "4/8": "DssdssBssdssMssdssBssdss",
    "5/8": "DssdssBssdssBssdssBssdssBssdss",
    "7/8": "DssdssBssdssBssdssBssdssBssdssBssdssBssdss",
    "9/8": "DsssssdsssssdsssssBsssssdsssssdsssssBsssssdsssssdsssss",
}
OLD_GRIDS = {ts: {F(k, 12): _CODE[c] for k, c in enumerate(text)} for ts, text in _OLD_TEXT.items()}


def grid(m: Metre, step: F) -> dict:
    return {k * step: m.weight(k * step) for k in range(int(m.bar_quarters / step))}


def m21_beatstrength_grid(ts: str, groups: str | None, step: F) -> dict:
    return m21_beat_strengths(ts, groups, step)


@pytest.mark.parametrize("ts", OLD + LEGACY)
def test_ungrouped_meters_reproduce_spec_metric_weight(ts):
    old = OLD_GRIDS[ts]
    m = Metre(ts)
    assert {p: m.weight(p) for p in old} == old
    # off the grid (a 32nd triplet, a 48th) the old rule gave 0.125 too
    assert all(m.weight(p + F(1, 48)) == 0.125 for p in old if (p + F(1, 48)) * 12 % 1)


@pytest.mark.parametrize("ts,beat", [("4/4", 1), ("6/8", F(3, 2)), ("12/8", F(3, 2)), ("3/8", F(3, 2)), ("2/8", F(1, 2)),
                                     ("4/8", F(1, 2)), ("5/8", F(1, 2)), ("7/8", F(1, 2)), ("9/8", F(3, 2)), ("1/4", 1)])
def test_beat_at_equals_old_beat_length(ts, beat):          # old Spec.beat_length values, incl. test_scorer.py's
    assert Metre(ts).beat_at(0) == beat and Metre(ts).beat0 == beat


def test_beat_accessors_grouped_and_next_beat():
    m = Metre("7/8", "2+2+3")
    assert m.beat_quarters == (1, 1, F(3, 2)) and m.beat_at(F(1, 2)) == 1 and m.beat_at(F(5, 2)) == F(3, 2)
    assert m.next_beat(F(5, 2)) == F(7, 2) and Metre("4/4").next_beat(F(7, 2)) == 4 and Metre("4/4").next_beat(1) == 2


def test_constructor_is_cached():
    assert Metre("4/4") is Metre("4/4") and Metre("5/4", "3+2") is not Metre("5/4", "2+3")


@pytest.mark.parametrize("ts,groups", STRICT)
def test_rank_equivalent_to_music21(ts, groups):
    ours, theirs = grid(Metre(ts, groups), F(1, 4)), m21_beatstrength_grid(ts, groups, F(1, 4))   # sixteenth grid
    assert ours.keys() == theirs.keys()
    assert all((ours[a] < ours[b]) == (theirs[a] < theirs[b]) for a in ours for b in ours)


@pytest.mark.parametrize("step", [F(1, 4), F(1, 12)])
@pytest.mark.parametrize("ts,groups", ALL_METERS)
def test_never_inverts_music21(ts, groups, step):
    ours, theirs = grid(Metre(ts, groups), step), m21_beatstrength_grid(ts, groups, step)
    assert ours.keys() == theirs.keys()
    assert not [(a, b) for a in ours for b in ours if ours[a] < ours[b] and theirs[a] > theirs[b]]


def test_grouped_meters():
    m = Metre("5/4", "3+2")
    assert m.weight(3) == 0.75 and m.weight(1) == 0.5 and m.group_starts == (0, 3)
    m = Metre("7/8", "2+2+3")
    assert [m.is_beat(F(k, 2)) for k in range(7)] == [1, 0, 1, 0, 1, 0, 0]
    assert m.is_downbeat(0) and not m.is_downbeat(1) and m.weight(F(7, 2)) == 1.0   # pos % bar


def test_weight_float_and_off_grid():
    assert Metre("4/4").weight(0.3333333) == Metre("4/4").weight(F(1, 3)) and Metre("4/4").weight(0.1) == 0.125
    assert Metre("4/4").weight(2.0000004) == 0.75 and Metre("4/4").weight(-1.0) == 0.5   # -1 = beat 4 of the bar before


def test_ace_timesignature():
    assert [Metre(*x).ace_timesignature()[0] for x in [("2/4",), ("3/4",), ("4/4",), ("6/8",), ("12/8",),
            ("5/4", "3+2"), ("7/8", "2+2+3"), ("7/4", "4+3"), ("9/8", "2+2+2+3")]] == \
        ["2", "3", "4", "6", "4", "2", "3", "2", "4"]
    assert Metre("4/4").ace_timesignature() == ("4", "") and Metre("12/8").ace_timesignature() == ("4", "in 12/8")
    assert Metre("5/4", "3+2").ace_timesignature() == ("2", "in 5/4")
    assert Metre("7/8").ace_timesignature()[0] == "4" and Metre("9/8").ace_timesignature()[0] == "3"


def test_unknown_meter():
    with pytest.raises(ValueError, match="5/4"):
        Metre("11/16")          # denominator 16 is not accepted
    with pytest.raises(ValueError, match="2\\+2\\+3"):
        Metre("7/8", "3+3+1")
    with pytest.raises(ValueError, match="n/4"):
        Metre("x/4")
    with pytest.raises(ValueError):
        Metre("0/4")


def test_hyper_weight():
    assert [hyper_weight(i) for i in range(8)] == [1.0, 0.5, 0.75, 0.5, 1.0, 0.5, 0.75, 0.5]
    assert [hyper_weight(i, 2) for i in range(4)] == [1.0, 0.5, 1.0, 0.5]
