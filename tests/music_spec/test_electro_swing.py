"""The electro_swing profile: the design's *Testing* cases on the real profile
(docs/superpowers/specs/2026-12-21-electro-swing-profile-design.md). The rule mechanics are also tested on a
neutral push profile in test_push_rule.py; this file pins the profile's own numbers.

Run: uv run --no-project --with pytest --with pronouncing --with numpy python -I -m pytest tests/music_spec -q
"""
import copy
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))

import test_push_rule as T  # noqa: E402
from scripts.music_spec import meter, score_spec, staged, styles  # noqa: E402
from scripts.music_spec.harmony import analyse, parse_key  # noqa: E402
from scripts.music_spec.spec import parse_chord  # noqa: E402

ES = styles.STYLES["electro_swing"]
CP = styles.COMMON_PRACTICE


def test_profile_numbers():
    assert ES.meters == {"4/4"} and ES.bpm_range == (115, 130) and ES.section_bars_multiple == 8
    assert ES.syncopation.push_offsets == (1.0, 0.5) and ES.syncopation.max_push_share == 0.3 and ES.min_syllable_s == 0.11
    assert ES.stress_on_beat == 0.8 and not ES.voice_leading.leading_tone_rises and ES.voice_leading.sevenths_fall and ES.start_on_tonic
    assert ES.blue_notes == {"major": (3, 6, 10), "minor": (6,)}
    assert ES.extensions == {"maj": (2, 9, 6), "dom": (2, 9), "m7": (2, 5), "m6": (2,), "hdim7": (5, 8)}


# ---- push rule ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("p,nxt,want", [(7.0, None, 8.0), (7.5, None, 8.0), (3.0, 5.0, 4.0), (3.5, 4.5, 4.0),
                                        (7.0, 8.0, 7.0), (0.5, None, 0.5)])
def test_felt_position(p, nxt, want):
    assert staged.felt_8ths(p, nxt, "4/4", ES) == want      # eighths; meter.felt_position is in quarters
    assert meter.felt_position(p / 2, None if nxt is None else nxt / 2, "4/4", CP) == p / 2


def test_song_with_pushes_under_the_cap_passes_and_over_it_fails(tmp_path):
    L, a = T.four_lines(tmp_path, [T.PUSH_LIGHT, T.STRAIGHT, T.PUSH_LOW, T.STRAIGHT], style="electro_swing", bpm=122)
    assert staged.validate_rhythm(L, a) == []
    L, a = T.four_lines(tmp_path, [T.PUSH_BOTH, T.STRAIGHT, T.PUSH_LOW, T.STRAIGHT], style="electro_swing", bpm=122)
    v = staged.validate_rhythm(L, a)
    assert len(v) == 1 and "line 1 (light, low); line 3 (cold)" in v[0] and "38 %" in v[0], v
    a["style"] = "common_practice"
    assert any("stressed syllables between beats (light, low)" in x for x in staged.validate_rhythm(L, a))


def test_rhythm_feasible_push_only_pattern_via_the_plan(tmp_path):
    lyr = tmp_path / "short.en.txt"
    lyr.write_text("lang: en\n[verse]\nand a l+ong d+ay,\nand a gr+ey w+ay,\nand a c+old n+ight,\n"
                   "and a sh+ort l+ight.\n", encoding="utf-8")
    L = staged.facts(lyr)
    a = {"plan": {"meter": "4/4", "key": "Cm", "bpm": 122, "climax_line": 1,
                  "lines": [{"bars": 2, "group": "A"}, {"bars": 2, "group": "A"},
                            {"bars": 2, "group": "A"}, {"bars": 2, "group": "A'"}]}}
    # 2-bar lines are feasible either way; a 1-bar plan is push-only
    for l in a["plan"]["lines"]:
        l["bars"] = 1
    a["style"] = "common_practice"
    assert any("no rhythm in 1 bar(s)" in x for x in staged.validate_plan(L, a))
    a["style"] = "electro_swing"
    v = staged.validate_plan(L, a)
    assert not any("no rhythm" in x for x in v)
    # each line is feasible only with a push: 4 of 8 stressed syllables, over the song's 30 % cap, which the plan
    # now checks too (review finding, Medium); before that the section length was the only complaint
    assert any(x.startswith("the plan needs at least 4 of 8 stressed syllables pushed (50 %)") for x in v), v


# ---- plan --------------------------------------------------------------------------------------------------

def test_plan_limits_name_the_allowed_range(tmp_path):
    L, a = T.four_lines(tmp_path, [T.STRAIGHT] * 4, style="electro_swing", bpm=100)
    v = staged.validate_plan(L, a)
    assert "bpm must be 115-130 in the electro_swing style" in v
    a["plan"]["bpm"], a["plan"]["meter"] = 122, "3/4"
    assert any("meter must be one of ['4/4'] in the electro_swing style" in x for x in staged.validate_plan(L, a))


def test_v3_verse_of_four_two_bar_lines_passes_the_section_rule():
    lines = staged.facts(REPO / "data/song_spec/lyrics/umka.v3.en.txt")
    a = {"plan": {"meter": "4/4", "key": "Cm", "bpm": 122, "climax_line": 1,
                  "lines": [{"bars": 2, "group": "A"} for _ in lines]}, "style": "electro_swing"}
    assert not any("multiple of 8" in x for x in staged.validate_plan(lines, a))


# ---- harmony -----------------------------------------------------------------------------------------------

def reading(st, sym, key="C"):
    return analyse([sym], parse_key(key), st).readings[0]


def test_tritone_sub_is_a_dominant_only_in_electro_swing():   # Task 13: readings, not Style.role
    assert (reading(ES, "Db7").kind, reading(ES, "Db7").function) == ("tritone_sub", "D")   # chord_menu bII7
    assert reading(CP, "Db7").function != "D"                  # alone, no target: chromatic colour
    assert (reading(ES, "Bb7").kind, reading(ES, "Bb7").function) == ("backdoor", "D")      # backdoor bVII7
    assert reading(ES, "G").function != "D"        # V without the 7th is not dominant (dominant_needs_seventh)
    assert reading(CP, "G").function == "D"


@pytest.mark.parametrize("sym,es,cp", [("Dm7", "S", "S"), ("Dm7b5", "S", "S"), ("Dm", "S", "S"),
                                       ("Dm6", "other", "S"), ("Dm(maj7)", "other", "other"),
                                       ("D", "other", "other"), ("D7", "other", "other"), ("Dmaj7", "other", "other")])
def test_ii_is_predominant_only_as_m7_half_diminished_or_minor(sym, es, cp):
    """Electro swing's ii is a predominant only as m7, ø7 or a minor triad (style flag ii_predominant_qualities;
    the brief states it); common practice also reads Dm6 as the ii predominant. D, D7, Dmaj7 read as applied or
    chromatic chords in both styles (Task 13: they were PD by their root before)."""
    assert (reading(ES, sym).function == "S") == (es == "S")
    assert (reading(CP, sym).function == "S") == (cp == "S")


def harmony_case(tmp_path, last_chords):
    L, a = T.four_lines(tmp_path, [T.STRAIGHT] * 4, style="electro_swing", bpm=122)
    a["harmony"] = {"lines": [{"chords": "C Am7 | Dm7 G7", "cadence": "HC"}, {"chords": "C | G7 Am7", "cadence": "DC"},
                              {"chords": "C Am7 | Dm7 G7", "cadence": "HC"}, {"chords": last_chords, "cadence": "PAC"}]}
    a["plan"]["lines"] = [{"bars": 2, "group": g} for g in "ABAC"]
    return L, a


@pytest.mark.parametrize("final", ["C6", "C6/9", "C", "Cmaj7"])
def test_sixth_chords_are_accepted_as_the_final_tonic(tmp_path, final):
    L, a = harmony_case(tmp_path, f"C | G7 {final}")
    assert staged.validate_harmony(L, a) == []


def test_final_needs_a_dominant_seventh_and_a_stable_tonic(tmp_path):
    L, a = harmony_case(tmp_path, "C | G C")             # plain V: not a dominant in this style
    assert any("a PAC needs V7" in x for x in staged.validate_harmony(L, a))
    L, a = harmony_case(tmp_path, "C | Db7 C6")          # tritone substitute
    assert staged.validate_harmony(L, a) == []
    L, a = harmony_case(tmp_path, "Cm | G7 Cm(maj7)")    # minor-major seventh is not a final tonic
    assert any("a PAC needs" in x for x in staged.validate_harmony(L, a))
    L, a = harmony_case(tmp_path, "C | G7 C")
    a["style"] = "common_practice"
    assert staged.validate_harmony(L, a) == []


def test_extensions_are_chord_tones_by_quality():   # Task 13: harmony.note_role, not Style.chord_tones
    from test_styles import tones
    assert {2, 9, 6} <= tones(ES, "C6")
    assert {9, 11} <= tones(ES, "G7")       # A (9th) and E (13th) over G7
    assert {4, 7} <= tones(ES, "Dm7")       # E (9th) and G (11th) over Dm7
    assert not {4, 7} & tones(CP, "Dm7")
    assert tones(ES, "Bdim7") == parse_chord(0.0, "Bdim7").pcs


# ---- blue notes ---------------------------------------------------------------------------------------------

def test_held_blue_third_passes_for_electro_swing_and_fails_for_common_practice(tmp_path):
    L, a = T.two_line_surface(tmp_path, style="electro_swing")
    a["harmony"]["lines"][0]["chords"] = "C | G7"
    assert staged.validate_surface(L, a) == []
    a["style"] = "common_practice"
    assert "line 1, note 2: an unprepared non-chord tone (leapt into and out of); a note outside the chord must be reached or left by step" in staged.validate_surface(L, a)


def test_blue_note_over_a_predominant_chord_must_move_by_step(tmp_path):
    L, a = T.two_line_surface(tmp_path, line1_chords="F | G7", line1_pitches="A4 Eb4 A4 D4", style="electro_swing")
    assert "line 1, note 2: an unprepared non-chord tone (leapt into and out of); a note outside the chord must be reached or left by step" in staged.validate_surface(L, a)


def test_in_key_share_counts_blue_notes_only_under_electro_swing(tmp_path):
    body = "chords: C | C\nthe:Eb4:2 light:Eb4:2 is:Eb4:2 low:C4:10"
    assert score_spec.gates(T.spec_from_lead(tmp_path, body))["G3_key"]
    assert score_spec.gates(T.spec_from_lead(tmp_path, body, style="electro_swing"))["G3_key"] is None


# ---- syllable floor -----------------------------------------------------------------------------------------

def test_sixteenth_syllable_passes_rhythm_and_g5_under_electro_swing(tmp_path):
    """A sixteenth at 125 bpm is 0.12 s."""
    body = "chords: C | C\n~:2 the:E4:0.5 light:G4:1.5 is:E4:2 low:C4:10"
    assert "shorter than 0.15s" in score_spec.gates(T.spec_from_lead(tmp_path, body, bpm=125))["G5_singable"]
    assert score_spec.gates(T.spec_from_lead(tmp_path, body, bpm=125, style="electro_swing"))["G5_singable"] is None
    L, a = T.four_lines(tmp_path, ["~1.5 0.5 2 2 | 8 ~2"] + [T.STRAIGHT] * 3, style="electro_swing", bpm=125)
    assert not any("lasts" in x for x in staged.validate_rhythm(L, a))
    b = copy.deepcopy(a)
    b["style"] = "common_practice"
    assert any("lasts 0.12 s at 125 bpm" in x for x in staged.validate_rhythm(L, b))


# ---- the brief ----------------------------------------------------------------------------------------------

def test_brief_carries_the_profile_limits_and_its_handbook_section():
    from scripts.music_spec import staged_run
    lines = staged.facts(REPO / "data/song_spec/lyrics/umka.v3.en.txt")
    for stage in staged.STAGES:
        p = staged_run.prompt(stage, lines, {"style": "electro_swing"}, "en", "", None)
        assert "## Electro-swing" in p, stage
        assert "115-130 bpm" in p and "multiple of 8" in p and "at most 30% of the song's stressed" in p
        assert "a sung syllable lasts at least 0.11 s" in p and "blue notes" in p and "bII7, bVII7" in p
    plan = staged_run.prompt("plan", lines, {"style": "electro_swing"}, "en", "", None)
    assert '"bpm": <115-130>' in plan and "meter one of 4/4;" in plan
    cp = staged_run.prompt("plan", lines, {"style": "common_practice"}, "en", "", None)
    assert '"bpm": <50-140>' in cp and "meter one of 2/4 3/4 4/4 6/8 12/8;" in cp
    assert "## Electro-swing" not in cp and "blue notes" not in cp
