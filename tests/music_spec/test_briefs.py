"""The brief prints each style's chord menu, cadence patterns, rhythm devices, form template and modes
(composer-fundamentals design, *The brief prints the menu*; plan Task 32). Common practice's style limits stay empty
and the electro-swing brief stays word for word (tests/music_spec/test_electro_brief.py).
"""
import dataclasses
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.music_spec import staged_run, styles  # noqa: E402
from scripts.music_spec.styles import (BLUES, COMMON_PRACTICE, ELECTRO_SWING, JAZZ_STANDARD,  # noqa: E402
                                       MODAL_SOUL_JAZZ, STYLES)

NEW = (BLUES, JAZZ_STANDARD, MODAL_SOUL_JAZZ)


def test_common_practice_style_limits_empty():
    assert staged_run.style_limits(COMMON_PRACTICE) == ""


def test_electro_brief_unchanged():
    sys.path.insert(0, str(REPO / "tests/music_spec"))
    from test_electro_brief import ELECTRO_BRIEF_BEFORE
    assert staged_run.style_limits(ELECTRO_SWING) == ELECTRO_BRIEF_BEFORE


@pytest.mark.parametrize("st", NEW, ids=lambda s: s.name)
def test_brief_prints_menu_cadences_template_modes(st):
    brief = staged_run.limits(st)
    for e in st.chord_menu:
        assert e.figure in brief and e.explain in brief, e.figure
    for name in st.cadences:
        assert name in brief, name
    for t in st.form.templates - {"free"}:
        assert t in brief, t
    if st.modes != COMMON_PRACTICE.modes:          # major and minor go unsaid, as in common practice
        for m in st.modes:
            assert m in brief, m


def test_brief_named_figures():
    assert "V7/x" in staged_run.limits(JAZZ_STANDARD) and "subV7" in staged_run.limits(JAZZ_STANDARD)
    assert "bVI7" not in staged_run.limits(MODAL_SOUL_JAZZ) and "I7" in staged_run.limits(BLUES)


def test_brief_rhythm_devices():
    assert "pushes" in staged_run.limits(BLUES)
    assert "sixteenth" in staged_run.limits(MODAL_SOUL_JAZZ)
    assert "triplet" in staged_run.limits(JAZZ_STANDARD) and "triplet" in staged_run.limits(BLUES)
    for st in NEW:
        assert "pickup" not in staged_run.limits(st)
    with_pickups = dataclasses.replace(BLUES, name="blues_pickups",
                                       form=dataclasses.replace(BLUES.form, pickups=True))
    assert "pickup" in staged_run.style_limits(with_pickups)
    named = dataclasses.replace(BLUES, name="blues_tresillo", syncopation=dataclasses.replace(
        BLUES.syncopation, named_patterns=(("tresillo", (3, 3, 2)),)))
    assert "tresillo" in staged_run.style_limits(named)


def test_open_line_wording():
    assert "at least one line ends" in staged_run.limits(COMMON_PRACTICE)
    assert "no line needs to end open" in staged_run.limits(MODAL_SOUL_JAZZ)


def test_handbook_sections_found():
    """Every section a profile names is a `## ` heading of the handbook, and the stage brief carries the style's own
    section."""
    text = staged_run.HANDBOOK.read_text(encoding="utf-8")
    for st in STYLES.values():
        for h in st.handbook:
            assert f"\n## {h}" in text, (st.name, h)
    for st in NEW:
        own = [h for h in st.handbook if h not in COMMON_PRACTICE.handbook]
        assert own
        for stage in ("plan", "harmony", "surface"):
            got = staged_run.handbook_sections(stage, st)
            assert all(f"## {h}" in got for h in own), (st.name, stage)


def test_songs_for_new_styles():
    for st in NEW:
        song = staged_run.song_for(st.name)
        assert "Umka" in song and song != staged_run.song_for("some_other_style")
        assert "Dasha" not in song


# ---- fix round 1: modes for every new style; stable sevenths from the style's data -------------------------------

def test_jazz_brief_prints_its_modes():
    assert "plan: the key's mode: major, minor" in staged_run.limits(JAZZ_STANDARD)


def test_stable_sevenths_line_from_the_style():
    assert "dominant sevenths are stable here (I7, IV7, V7)" in staged_run.limits(BLUES)
    m = staged_run.limits(MODAL_SOUL_JAZZ)
    assert "bVI7" not in m and "I7, IV7, V7" not in m   # no colour dominants: the mode is held
    assert "dominant sevenths are stable here: their sevenths need not fall" in m
    bare = dataclasses.replace(BLUES, name="blues_no_menu", chord_menu=())
    assert "dominant sevenths are stable here: their sevenths need not fall" in staged_run.style_limits(bare)


def test_blues_brief_names_every_ending():
    assert "the song ends with PAC (or I-held, PC); no line needs to end open" in staged_run.limits(BLUES)
