"""The push rule (meter.felt_position) and its consumers, and blue notes, on a test profile with pushes
(docs/superpowers/specs/2026-12-21-electro-swing-profile-design.md, *The push rule*, *Blue notes*, and the
builder-check rulings). test_electro_swing.py runs the same cases on the real electro_swing profile.

Run: uv run --no-project --with pytest --with pronouncing --with numpy python -I -m pytest tests/music_spec -q
"""
import contextlib
import copy
import dataclasses
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.music_spec import meter, score_spec, staged, styles  # noqa: E402
from scripts.music_spec.compose import build  # noqa: E402
from scripts.music_spec.lyrics import load_lyrics  # noqa: E402
from scripts.music_spec.spec import attach_sidecar, from_abc  # noqa: E402

PUSH = dict(syncopation=styles.SyncopationRules(push_offsets=(1.0, 0.5), max_push_share=0.3),
            blue_notes={"major": (3, 6, 10), "minor": (6,)}, min_syllable_s=0.11)


@contextlib.contextmanager
def push_style(name="test_push", **extra):
    st = dataclasses.replace(styles.COMMON_PRACTICE, name=name, **{**PUSH, **extra})
    styles.STYLES[name] = st
    try:
        yield st
    finally:
        del styles.STYLES[name]


CP = styles.COMMON_PRACTICE


# ---- felt_position -----------------------------------------------------------------------------------------

@pytest.mark.parametrize("p,nxt,want", [   # eighths here; meter.felt_position takes quarters
    (7.0, None, 8.0),    # an eighth before beat 1 of the next bar, held
    (7.5, None, 8.0),    # a sixteenth before beat 1
    (3.0, 5.0, 4.0),     # an eighth before beat 3 (mid-bar), the next syllable after it
    (3.5, 4.5, 4.0),     # a sixteenth before beat 3
    (1.0, None, 2.0),    # onto beat 2: weight 0.5 counts (design minor call)
    (7.0, 8.0, 7.0),     # not a push: the next syllable lands on the beat
    (3.0, 4.0, 3.0),
    (0.5, None, 0.5),    # not a push: p + 1 and p + 0.5 are weak eighths
    (2.5, None, 2.5),
    (4.0, None, 4.0),    # already on a beat
])
def test_felt_position_cases(p, nxt, want):
    with push_style() as st:
        assert 2 * meter.felt_position(p / 2, None if nxt is None else nxt / 2, "4/4", st) == want


@pytest.mark.parametrize("p,nxt", [(7.0, None), (3.5, 4.5), (1.0, None), (0.5, 3.0)])
def test_common_practice_returns_its_input(p, nxt):
    assert meter.felt_position(p / 2, None if nxt is None else nxt / 2, "4/4", CP) == p / 2


def test_felt_position_in_six_eight():
    """6/8: beats on eighths 0 and 3 (quarters 0 and 1.5); an eighth before beat 2, held, is felt on it."""
    with push_style() as st:
        assert meter.felt_position(1.0, None, "6/8", st) == 1.5
        assert meter.felt_position(0.5, None, "6/8", st) == 0.5
        assert staged.felt_8ths(2.0, None, "6/8", st) == 3.0


# ---- validate_rhythm: per line stress-on-beat, per song push cap -------------------------------------------

LYR = "lang: en\n[verse]\nThe l+ight is l+ow,\nThe n+ight is l+ong,\nThe r+oad is c+old,\nThe w+ind is str+ong.\n"
STRAIGHT = "~2 2 2 2 | 6 ~2"       # stresses on 4 (mid-bar) and 8 (downbeat)
PUSH_LIGHT = "~2 1 2 3 | 6 ~2"     # 'light' at 3, held to 5: felt on 4
PUSH_LOW = "~2 2 2 1 7 ~2"         # 'low' at 7, held over the barline: felt on 8
PUSH_BOTH = "~2 1 2 2 7 ~2"


def four_lines(tmp_path, rhythms, style="test_push", bpm=80):
    lyr = tmp_path / "four.en.txt"
    lyr.write_text(LYR, encoding="utf-8")
    a = {"plan": {"meter": "4/4", "key": "C", "bpm": bpm, "climax_line": 1,
                  "lines": [{"bars": 2, "group": g} for g in "ABCD"]},
         "rhythm": {"lines": [{"rhythm": r} for r in rhythms]}, "style": style}
    return staged.facts(lyr), a


def test_song_with_pushes_in_several_lines_under_the_cap_passes(tmp_path):
    with push_style():
        L, a = four_lines(tmp_path, [PUSH_LIGHT, STRAIGHT, PUSH_LOW, STRAIGHT])   # 2 of 8 stressed pushed
        assert staged.validate_rhythm(L, a) == []


def test_same_song_with_more_pushes_fails_naming_them(tmp_path):
    with push_style():
        L, a = four_lines(tmp_path, [PUSH_BOTH, STRAIGHT, PUSH_LOW, STRAIGHT])    # 3 of 8 = 38 %
        v = staged.validate_rhythm(L, a)
        assert len(v) == 1, v
        assert v[0].startswith("3 of 8 stressed syllables are pushed (38 %)"), v
        assert "line 1 (light, low)" in v[0] and "line 3 (cold)" in v[0] and "at most 30 %" in v[0]


def test_line_with_two_pushes_passes_when_the_song_stays_under_the_cap(tmp_path):
    """The ruling: lines are free, the cap is per song."""
    with push_style():
        L, a = four_lines(tmp_path, [PUSH_BOTH, STRAIGHT, STRAIGHT, STRAIGHT])
        assert staged.validate_rhythm(L, a) == []


def test_the_same_pushed_line_fails_stress_on_beat_under_common_practice(tmp_path):
    L, a = four_lines(tmp_path, [PUSH_LIGHT, STRAIGHT, STRAIGHT, STRAIGHT], style="common_practice")
    v = staged.validate_rhythm(L, a)
    assert v == ["line 1: stressed syllables between beats (light); stresses go on beats"], v


def test_stress_message_names_the_pushed_syllables(tmp_path):
    """A line that still fails stress-on-beat says which syllables were counted as pushed."""
    with push_style():
        # 'light' pushed (felt on 4); 'low' at 8.5: neither 9 nor 9.5 is a beat, so not a push -> 1 of 2 on beats
        L, a = four_lines(tmp_path, ["~2 1 2 3.5 3.5 ~4", STRAIGHT, STRAIGHT, STRAIGHT])
        v = staged.validate_rhythm(L, a)
        assert any("(low)" in x and "pushed onto a beat, counted as on it: light" in x for x in v), v


# ---- rhythm_feasible ---------------------------------------------------------------------------------------

def test_rhythm_feasible_accepts_a_push_only_pattern():
    """x x / / in one bar of 4/4: no straight rhythm puts both stresses on beats with the other rules kept;
    with pushes one exists. Common practice still rejects it."""
    pat = (False, False, True, True)
    assert not staged.rhythm_feasible(pat, "4/4", 1, 4, 0.8, 0.2)
    assert staged.rhythm_feasible(pat, "4/4", 1, 4, 0.8, 0.2, (1.0, 0.5))


def test_plan_uses_the_push_search(tmp_path):
    lyr = tmp_path / "short.en.txt"
    lyr.write_text("lang: en\n[verse]\nand a l+ong d+ay,\nand a gr+ey w+ay.\n", encoding="utf-8")
    L = staged.facts(lyr)
    assert [l.pattern for l in L] == ["xx//", "xx//"]
    a = {"plan": {"meter": "4/4", "key": "C", "bpm": 120, "climax_line": 1,
                  "lines": [{"bars": 1, "group": "A"}, {"bars": 1, "group": "A'"}]}}
    assert any("no rhythm in 1 bar(s)" in x for x in staged.validate_plan(L, a))
    with push_style():
        a["style"] = "test_push"
        assert not any("no rhythm" in x for x in staged.validate_plan(L, a))


# ---- validate_surface: felt chord, blue notes --------------------------------------------------------------

def two_line_surface(tmp_path, line1_chords="C | G", line1_pitches="G4 Eb4 G4 D4", style="test_push"):
    lyr = tmp_path / "two.en.txt"
    lyr.write_text("lang: en\n[verse]\nThe l+ight is l+ow,\nThe n+ight is l+ong.\n", encoding="utf-8")
    a = {"plan": {"meter": "4/4", "key": "C", "bpm": 80, "climax_line": 1,
                  "lines": [{"bars": 2, "group": "A"}, {"bars": 2, "group": "B"}]},
         "harmony": {"lines": [{"chords": line1_chords, "cadence": "HC"}, {"chords": "G7 | C", "cadence": "PAC"}]},
         "skeleton": {"lines": [{"notes": "G4 | D4"}, {"notes": "D4 | C4"}]},
         "rhythm": {"lines": [{"rhythm": "~2 2 2 2 | 6 ~2"}, {"rhythm": "~2 2 2 2 | 6 ~2"}]},
         "surface": {"lines": [{"pitches": line1_pitches}, {"pitches": "D4 B3 D4 C4"}]}, "style": style}
    return staged.facts(lyr), a


def test_held_blue_third_over_the_tonic(tmp_path):
    """Eb over C, leapt into and out of: colour for a blues style, an unprepared non-chord tone otherwise."""
    with push_style():
        L, a = two_line_surface(tmp_path)
        assert staged.validate_surface(L, a) == []
        a["style"] = "common_practice"
        assert staged.validate_surface(L, a) == ["line 1, note 2: an unprepared non-chord tone (leapt into and out of); a note outside the chord must be reached or left "
                                                 "by step"]


def test_blue_note_over_a_predominant_chord_moves_by_step(tmp_path):
    with push_style():
        L, a = two_line_surface(tmp_path, line1_chords="F | G", line1_pitches="A4 Eb4 A4 D4")
        assert "line 1, note 2: an unprepared non-chord tone (leapt into and out of); a note outside the chord must be reached or left by step" in \
            staged.validate_surface(L, a)
        L, a = two_line_surface(tmp_path, line1_chords="F | G", line1_pitches="A4 Eb4 F4 D4")  # left by step
        assert not any("note 2" in x for x in staged.validate_surface(L, a))


def test_pushed_note_is_judged_against_the_next_chord(tmp_path):
    """'light' at 3 over C, held over the change to F at 4: a pushed A is a tone of F (the felt chord)."""
    with push_style():
        L, a = two_line_surface(tmp_path, line1_chords="C F | G", line1_pitches="G4 A4 F4 D4")
        a["skeleton"]["lines"][0]["notes"] = "G4 A4 | D4"
        a["rhythm"]["lines"][0]["rhythm"] = "~2 1 3 2 | 6 ~2"           # light at 3 -> felt on 4 (F)
        assert staged.validate_surface(L, a) == []


def test_pushed_note_against_the_old_chord_under_common_practice(tmp_path):
    """The same A sung at 3 over C, entered and left by leap: under common practice it is a non-chord tone of C."""
    L, a = two_line_surface(tmp_path, line1_chords="C F | G", line1_pitches="E4 A4 C5 D4", style="common_practice")
    a["skeleton"]["lines"][0]["notes"] = "E4 C5 | D4"
    a["rhythm"]["lines"][0]["rhythm"] = "~2 1 3 2 | 6 ~2"
    assert "line 1, note 2: an unprepared non-chord tone (leapt into and out of); a note outside the chord must be reached or left by step" in staged.validate_surface(L, a)
    with push_style():
        a["style"] = "test_push"
        assert not any("note 2" in x for x in staged.validate_surface(L, a))


# ---- score_spec: in-key share, syllable floor, felt weights ------------------------------------------------

def spec_from_lead(tmp_path, body: str, bpm=80, key="C", lyric="lang: en\n[verse]\nThe l+ight is l+ow.\n",
                   style="common_practice"):
    lyr = tmp_path / "s.en.txt"
    lyr.write_text(lyric, encoding="utf-8")
    lead = f"meter: 4/4\nkey: {key}\nbpm: {bpm}\nlyrics: {lyr}\n% verse\n{body}\n"
    abc, side = build(lead)
    s = attach_sidecar(from_abc(abc), side, load_lyrics(lyr))
    s.style = style
    return s


def test_in_key_share_counts_blue_notes_only_with_a_blues_style(tmp_path):
    body = "chords: C | C\nthe:Eb4:2 light:Eb4:2 is:Eb4:2 low:C4:10"
    s = spec_from_lead(tmp_path, body)
    assert "of vocal duration in C" in (score_spec.gates(s)["G3_key"] or "")
    with push_style():
        s = spec_from_lead(tmp_path, body, style="test_push")
        assert score_spec.gates(s)["G3_key"] is None


def test_syllable_floor_in_gate_g5(tmp_path):
    """A sixteenth at 125 bpm lasts 0.12 s: under the 0.15 s common-practice floor, over a 0.11 s one."""
    body = "chords: C | C\n~:2 the:E4:0.5 light:G4:1.5 is:E4:2 low:C4:10"
    s = spec_from_lead(tmp_path, body, bpm=125)
    assert "shorter than 0.15s" in (score_spec.gates(s)["G5_singable"] or "")
    with push_style():
        s = spec_from_lead(tmp_path, body, bpm=125, style="test_push")
        assert score_spec.gates(s)["G5_singable"] is None


def test_felt_weight_in_rhythm_harmony_and_phrase_scores(tmp_path):
    """'light' sung on the and of 2 (q1.5), held over beat 3 (q2), where the chord changes to G: pushed. It is
    then not a syncopation, its D is judged against G (a chord tone), and phrase_check weighs it as beat 3."""
    from scripts.music_spec import phrase_check
    body = "chords: C G | C\nthe:E4:3 light:D4:2 is:E4:1 low:C4:10"
    s_cp = spec_from_lead(tmp_path, body)
    with push_style():
        s_p = spec_from_lead(tmp_path, body, style="test_push")
        assert list(s_p.felt_onsets().values()) == [2.0] and s_cp.felt_onsets() == {}
        assert score_spec.rhythm_scores(s_cp)["syncopation"] == 1.0     # one syncopation in four notes
        assert score_spec.rhythm_scores(s_p)["syncopation"] == 0.5      # none
        assert score_spec.harmony_scores(s_p)["chord_tone_fit"] > score_spec.harmony_scores(s_cp)["chord_tone_fit"]
        w = [n.weight for n in phrase_check.from_spec(s_p, "p").phrases[0].notes]
        assert w[1] == 0.75
    assert [n.weight for n in phrase_check.from_spec(s_cp, "c").phrases[0].notes][1] == 0.25


def test_text_scores_use_the_felt_weight(tmp_path):
    """'hold-ing': 'hold' on the and of 3, held over beat 4, 'ing' longer after it. Straight, 'ing' outweighs the
    stress; with the push, 'hold' is felt on beat 4 and outweighs it."""
    lyric = "lang: en\n[verse]\nThe l+ight is h+old-ing.\n"
    body = "chords: C | C\nthe:E4:2 light:G4:2 is:E4:1 hold:D4:2 ing:C4:3 ~:6"
    s_cp = spec_from_lead(tmp_path, body, lyric=lyric)
    assert score_spec.text_scores(s_cp)["stress_fit"] < 1.0
    with push_style():
        s_p = spec_from_lead(tmp_path, body, lyric=lyric, style="test_push")
        assert score_spec.text_scores(s_p)["stress_fit"] == 1.0


def test_align_gives_a_held_stressed_syllable_the_felt_weight(tmp_path):
    """Four notes for 'the hold-ing': q0, q1.5 held over beat 3 (q2), q3, q3.5. Straight, 'hold' goes on the beat
    note q3; with pushes the held q1.5 note is felt on beat 3 (weight 0.75) and wins."""
    from scripts.music_spec.align import align
    lyr = tmp_path / "a.en.txt"
    lyr.write_text("lang: en\n[verse]\nThe h+old-ing.\n", encoding="utf-8")
    lead = f"meter: 4/4\nkey: C\nbpm: 100\nlyrics: {lyr}\n% verse\nchords: C | C\nx:C4:3 x:D4:3 x:E4:1 x:F4:1 ~:8\n"
    s = from_abc(build(lead)[0])
    assert align(s, load_lyrics(lyr)) == ["the _ hold ing"]
    with push_style():
        assert align(s, load_lyrics(lyr), style="test_push")[0].split()[:2] == ["the", "hold"]  # hold on q1.5
