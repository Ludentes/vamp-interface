"""Style profiles (scripts/music_spec/styles.py) and the electro-swing profile
(docs/superpowers/specs/2026-12-21-electro-swing-profile-design.md, *Testing*).

Run: uv run --no-project --with pytest --with pronouncing --with numpy python -I -m pytest tests/music_spec -q
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.music_spec import meter, staged, styles  # noqa: E402


def test_staged_reexports_the_style_names():
    """Existing callers import these from staged; they must be the very objects styles.py owns (a test that adds a
    profile to staged.STYLES must reach the validators)."""
    for name in ("Cadence", "Style", "COMMON_PRACTICE", "STYLES", "style_of"):
        assert getattr(staged, name) is getattr(styles, name)
    assert staged.felt_position is meter.felt_position


# ---- step 2: new Style fields with common-practice defaults -------------------------------------------------

import contextlib  # noqa: E402
import copy  # noqa: E402
import dataclasses  # noqa: E402

import pytest  # noqa: E402

from scripts.music_spec.harmony import analyse, note_role, parse_key  # noqa: E402
from scripts.music_spec.spec import parse_chord  # noqa: E402


@contextlib.contextmanager
def custom_style(**fields):
    st = dataclasses.replace(styles.COMMON_PRACTICE, name="test_custom", **fields)
    styles.STYLES[st.name] = st
    try:
        yield st
    finally:
        del styles.STYLES[st.name]


def period(tmp_path):
    """The two-line period of test_scorer._staged_fixture: passes every stage under common practice."""
    lyr = tmp_path / "period.en.txt"
    lyr.write_text("lang: en\n[verse]\nThe l+ight is l+ow,\nThe n+ight is l+ong.\n", encoding="utf-8")
    a = {"plan": {"meter": "4/4", "key": "C", "bpm": 80, "climax_line": 2,
                  "lines": [{"bars": 2, "group": "A"}, {"bars": 2, "group": "A'"}]},
         "harmony": {"lines": [{"chords": "C F | G", "cadence": "HC"}, {"chords": "C F | G C", "cadence": "PAC"}]},
         "skeleton": {"lines": [{"notes": "E4 F4 | D4"}, {"notes": "E4 F4 | D4 C4"}]},
         "rhythm": {"lines": [{"rhythm": "~2 2 2 2 | 6 ~2"}, {"rhythm": "~2 2 2 2 | 4 _2 ~2"}]},
         "surface": {"lines": [{"pitches": "E4 F4 E4 D4"}, {"pitches": "E4 F4 E4 D4 C4"}]}}
    return staged.facts(lyr), a


def test_common_practice_defaults_reproduce_the_old_constants():
    cp = styles.COMMON_PRACTICE
    assert cp.meters == frozenset({"2/4", "3/4", "4/4", "6/8", "12/8"})
    assert [float(meter.Metre(m).bar_quarters) for m in meter.METER_ORDER] == [2, 3, 4, 3, 6]   # old METERS / 8
    assert cp.bpm_range == (50, 140) and cp.start_on_tonic
    assert cp.section_bars_multiple == 1 and cp.extensions == {} and not cp.dominant_needs_seventh
    assert cp.blue_notes == {} and cp.min_syllable_s == 0.15 == staged.MIN_SYLLABLE_S


@pytest.mark.parametrize("sym,q", [("C", "maj"), ("C6", "maj"), ("C6/9", "maj"), ("Cmaj7", "maj"), ("Cadd9", "maj"),
                                   ("G7", "dom"), ("G9", "dom"), ("G13", "dom"), ("G7b9", "dom"), ("G7sus4", "dom"),
                                   ("Dm7", "m7"), ("Cm6", "m6"), ("Cm", "m"), ("Cm(maj7)", "mmaj7"),
                                   ("Bm7b5", "hdim7"), ("Bdim7", "dim7"), ("Bdim", "dim"), ("Caug", "aug"),
                                   ("Csus4", "sus"), ("Db7", "dom"), ("Bb7", "dom")])
def test_chord_quality(sym, q):
    assert styles.chord_quality(parse_chord(0.0, sym)) == q


def tones(st, sym, key="C"):
    """The pitch classes harmony.note_role sings as chord tones over a chord (its own tones and extensions)."""
    k = parse_key(key)
    r = analyse([sym], k, st).readings[0]
    return frozenset(pc for pc in range(12) if note_role(60 + pc, r, k, st) in ("chord_tone", "extension"))


def test_extensions_by_chord_quality():   # Task 13: Style.chord_tones moved into harmony.note_role
    with custom_style(extensions={"maj": (2, 9, 6), "dom": (2, 9)}) as st:
        assert 2 in tones(st, "C")                                                        # D over C
        assert 6 in tones(st, "C")                                                        # F# (#11) over C
        assert 9 in tones(st, "G7") and 4 in tones(st, "G7")
        assert 2 not in tones(st, "Cm")                                                   # m: none here
    assert tones(styles.COMMON_PRACTICE, "C") == frozenset({0, 4, 7})


def test_bpm_range_meters_and_section_multiple_reach_the_plan(tmp_path):
    L, a = period(tmp_path)
    assert staged.validate_plan(L, a) == []
    with custom_style(bpm_range=(115, 130), meters=frozenset({"4/4"}), section_bars_multiple=8):
        a["style"] = "test_custom"
        v = staged.validate_plan(L, a)
        assert any("bpm must be 115-130 in the test_custom style" in x for x in v), v
        a["plan"]["bpm"] = 122
        v = staged.validate_plan(L, a)
        assert v == ["the verse (lines 1-2) has 4 bars; in the test_custom style a section's bars are a multiple "
                     "of 8"], v
        b = copy.deepcopy(a)
        for l in b["plan"]["lines"]:
            l["bars"] = 4
        assert staged.validate_plan(L, b) == []
        b["plan"]["meter"] = "3/4"
        assert any("meter must be one of ['4/4']" in x for x in staged.validate_plan(L, b))


def test_start_on_tonic_is_a_style_field(tmp_path):
    L, a = period(tmp_path)
    a["harmony"]["lines"][0]["chords"] = "F C | G"
    a["harmony"]["lines"][1]["chords"] = "F C | G C"
    assert any("start on the home chord" in x for x in staged.validate_harmony(L, a))
    with custom_style(start_on_tonic=False):
        a["style"] = "test_custom"
        assert staged.validate_harmony(L, a) == []


def test_min_syllable_floor_is_a_style_field(tmp_path):
    """A sixteenth at 130 bpm is 0.115 s: too short for common practice, enough for a 0.11 s floor."""
    L, a = period(tmp_path)
    a["plan"]["bpm"] = 130
    a["rhythm"]["lines"][1]["rhythm"] = "~1.5 0.5 2 2 | 6 _2 ~2"
    assert any("lasts 0.12 s at 130 bpm" in x for x in staged.validate_rhythm(L, a))
    with custom_style(min_syllable_s=0.11):
        a["style"] = "test_custom"
        assert not any("lasts" in x for x in staged.validate_rhythm(L, a))


def test_unknown_style_is_a_clear_error():
    with pytest.raises(ValueError, match="unknown style 'bebop'; known:"):
        styles.get_style("bebop")
    assert styles.get_style(None) is styles.COMMON_PRACTICE


# ---- step 4: the style travels with the draft ---------------------------------------------------------------

from scripts.music_spec.compose import build  # noqa: E402
from scripts.music_spec.lyrics import load_lyrics  # noqa: E402
from scripts.music_spec.spec import attach_sidecar, from_abc  # noqa: E402


def test_style_survives_lead_sheet_sidecar_and_spec(tmp_path):
    L, a = period(tmp_path)
    with custom_style():
        a["style"] = "test_custom"
        lead = staged.assemble(L, a, str(tmp_path / "period.en.txt"))
        assert "\nstyle: test_custom\n" in lead
        abc, side = build(lead)
        assert side["style"] == "test_custom" and "style" not in abc
        s = attach_sidecar(from_abc(abc), side, load_lyrics(tmp_path / "period.en.txt"))
        assert s.style == "test_custom"


def test_sidecar_without_style_is_common_practice(tmp_path):
    L, a = period(tmp_path)
    abc, side = build(staged.assemble(L, a, str(tmp_path / "period.en.txt")).replace("style: common_practice\n", ""))
    assert "style" not in side
    s = attach_sidecar(from_abc(abc), side, load_lyrics(tmp_path / "period.en.txt"))
    assert s.style == "common_practice"


def test_unknown_style_in_lead_or_sidecar_is_refused(tmp_path):
    L, a = period(tmp_path)
    lead = staged.assemble(L, a, str(tmp_path / "period.en.txt")).replace("style: common_practice", "style: bebop")
    with pytest.raises(ValueError, match="unknown style 'bebop'; known:"):
        build(lead)
    abc, side = build(lead.replace("style: bebop\n", ""))
    side["style"] = "bebop"
    with pytest.raises(ValueError, match="unknown style 'bebop'; known:"):
        attach_sidecar(from_abc(abc), side, load_lyrics(tmp_path / "period.en.txt"))


def test_committed_drafts_load_as_common_practice():
    from scripts.music_spec.spec import load_draft
    assert load_draft(REPO / "data/song_spec/drafts/umka_v3/v3_en_c1.abc").style == "common_practice"
