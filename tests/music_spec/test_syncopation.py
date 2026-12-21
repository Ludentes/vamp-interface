"""Syncopation as a measure (meter.syncopations, Longuet-Higgins & Lee: held across a stronger position; reported and
used to exempt named patterns) and as style data (styles.SyncopationRules); the score keeps today's definition
(meter.offbeat_held). Composer-fundamentals design, *Syncopation tolerance per style*; plan Task 20. Numbers from
pre-flight probe q5 on today's 4/4 weights: downbeat 1, mid-bar 0.75, beats 0.5, eighths 0.25."""
import dataclasses
import sys
from fractions import Fraction as F
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from scripts.music_spec import score_spec, staged, styles  # noqa: E402
from scripts.music_spec.meter import Metre, offbeat_held, syncopations  # noqa: E402
from scripts.music_spec.spec import Note, Spec, parse_chord  # noqa: E402
from scripts.music_spec.styles import COMMON_PRACTICE, ELECTRO_SWING, SyncopationRules  # noqa: E402

at44 = lambda t: (F(int(t // 4) * 4), Metre("4/4"))  # noqa: E731


def tresillo_bar():
    return [(F(0), F(3, 2)), (F(3, 2), F(3, 2)), (F(3), F(1))]   # 3 + 3 + 2 eighths


def test_tresillo_named_not_charged():
    assert syncopations(tresillo_bar(), at44, (("tresillo", (3, 3, 2)),)) == []
    s = syncopations(tresillo_bar(), at44)   # one: the note at 1.5 (0.25) held across the mid-bar 2.0 (0.75)
    assert [(x.onset, x.crossed, x.size) for x in s] == [(F(3, 2), 2, 0.5)]


def test_named_pattern_must_start_on_a_beat():
    shifted = [(F(1, 2), F(3, 2)), (F(2), F(3, 2)), (F(7, 2), F(1))]   # 3+3+2 from the and of 1: no occurrence
    assert syncopations(shifted, at44, (("tresillo", (3, 3, 2)),)) == syncopations(shifted, at44)


def test_push_onto_beat():          # (3.5, 1) crosses the next downbeat 4.0: 1.0 - 0.25
    assert [(s.crossed, s.size) for s in syncopations([(F(7, 2), F(1))], at44)] == [(4, 0.75)]


def test_held_offbeat():
    assert syncopations([(F(1, 2), F(1))], at44)[0].crossed == 1


def test_rest_broken_offbeat():
    assert syncopations([(F(1, 2), F(1, 2)), (F(3, 2), F(1, 2))], at44) == []


def test_beat_held_over_mid_bar_reported_not_scored():   # LHL charges it (0.5 -> 0.75); the score does not
    assert [(s.crossed, s.size) for s in syncopations([(F(1), F(2))], at44)] == [(2, 0.25)]
    assert offbeat_held(F(1), F(2), F(0), Metre("4/4")) is False


def test_score_rule_is_todays():
    assert [offbeat_held(on, d, F(0), Metre("4/4")) for on, d in tresillo_bar()] == [False, True, False]
    assert offbeat_held(F(7, 2), F(1), F(0), Metre("4/4")) is True


# audit p2 validate_rhythm: "eighth anticipation of beat 3 (light at 3, held over 4)" fits only with a push
LYR = "lang: en\n[verse]\nThe l+ight is l+ow,\nThe n+ight is l+ong,\nThe r+oad is c+old,\nThe w+ind is str+ong.\n"
STRAIGHT = "~2 2 2 2 | 6 ~2"
PUSH_ONLY = "~2 1 3 2 | 6 ~2"


def arts(style):
    return {"plan": {"meter": "4/4", "key": "C", "bpm": 122, "climax_line": 1,
                     "lines": [{"bars": 2, "group": g} for g in "ABCD"]},
            "rhythm": {"lines": [{"rhythm": r} for r in (PUSH_ONLY, STRAIGHT, STRAIGHT, STRAIGHT)]}, "style": style}


def test_push_only_line_style_dependent(tmp_path):
    lyr = tmp_path / "four.en.txt"
    lyr.write_text(LYR, encoding="utf-8")
    lines = staged.facts(lyr)
    assert staged.validate_rhythm(lines, arts("electro_swing")) == []
    assert staged.validate_rhythm(lines, arts("common_practice")) == [
        "line 1: stressed syllables between beats (light); stresses go on beats"]


def test_common_practice_rules_unchanged():
    fields = ("push_offsets", "max_push_share", "max_short_share", "max_equal_run")
    assert tuple(getattr(COMMON_PRACTICE.syncopation, f) for f in fields) == ((), 0.0, 0.2, 4)
    sr = COMMON_PRACTICE.syncopation
    assert (sr.named_patterns, sr.band, sr.sixteenth_density) == ((), (0.05, 0.3), None)
    assert tuple(getattr(ELECTRO_SWING.syncopation, f) for f in fields) == ((1.0, 0.5), 0.3, 0.2, 4)
    assert not any(hasattr(COMMON_PRACTICE, f) for f in ("push_offsets", "max_push_share", "max_short_share",
                                                         "max_equal_run"))


def _spec(notes, style="common_practice"):
    return Spec("s", 100, "C", [(4.0 * i, 4.0, (4, 4)) for i in range(2)],
                [Note(o, 60, d, "la", 0) for o, d in notes], [parse_chord(0, "C")], [], None, "", style)


def test_score_band_from_the_style_and_named_patterns_exempt():
    tres = [(0, 1.5), (1.5, 1.5), (3, 1), (4, 4)]          # one held offbeat of 4 notes: share 0.25
    assert score_spec.rhythm_scores(_spec(tres))["syncopation"] == 1.0                 # inside (0.05, 0.3)
    narrow = dataclasses.replace(COMMON_PRACTICE, name="t_narrow",
                                 syncopation=SyncopationRules(band=(0.0, 0.1)))
    named = dataclasses.replace(COMMON_PRACTICE, name="t_named",
                                syncopation=SyncopationRules(named_patterns=(("tresillo", (3, 3, 2)),)))
    styles.STYLES.update({narrow.name: narrow, named.name: named})
    try:
        assert score_spec.rhythm_scores(_spec(tres, "t_narrow"))["syncopation"] < 1.0
        assert score_spec.rhythm_scores(_spec(tres, "t_named"))["syncopation"] == 0.5   # the tresillo is no charge
    finally:
        del styles.STYLES[narrow.name], styles.STYLES[named.name]
