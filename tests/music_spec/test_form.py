"""Form templates, phrase types and hypermeter (composer-fundamentals design, *Style as data, form and the briefs
slice*; plan Task 30). Fixtures from the design audit's probe p3 (`exp_output/composer_fundamentals/probes/
p3_form_modal.py`: blues_aab_plan, blues_aab_harmony_A_Aprime, blues_aab_group_rule), as a twelve-bar AAB stanza.
"""
import contextlib
import copy
import dataclasses
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.music_spec import staged, styles  # noqa: E402
from scripts.music_spec.styles import TEMPLATES, Form, MenuEntry  # noqa: E402

BLUES_MENU = (MenuEntry("I7", "diatonic", "T", "tonic seventh, stable", "Blues"),
              MenuEntry("IV7", "diatonic", "S", "subdominant seventh, stable", "Blues"),
              MenuEntry("V7", "diatonic", "D", "dominant seventh", "Blues"))


@contextlib.contextmanager
def form_style(**form):
    st = dataclasses.replace(styles.COMMON_PRACTICE, name="test_form", chord_menu=BLUES_MENU,
                             open_line_required=False,
                             form=Form(**{"templates": frozenset({"free", "twelve_bar_aab"}), **form}))
    styles.STYLES[st.name] = st
    try:
        yield st
    finally:
        del styles.STYLES[st.name]


def aab(tmp_path):
    lyr = tmp_path / "aab.en.txt"
    lyr.write_text("lang: en\n[verse]\nI w+oke up th+is m+orn-ing,\nI w+oke up th+is m+orn-ing,\n"
                   "The s+un was g+one a-w+ay.\n", encoding="utf-8")
    a = {"style": "test_form",
         "plan": {"meter": "4/4", "key": "C", "bpm": 90, "climax_line": 3, "template": "twelve_bar_aab",
                  "lines": [{"bars": 4, "group": "A"}, {"bars": 4, "group": "A'"}, {"bars": 4, "group": "B"}]},
         "harmony": {"lines": [{"chords": "C7 | F7 | C7 | C7", "cadence": "PC"},       # quick-IV in bar 2
                               {"chords": "F7 | F7 | C7 | C7", "cadence": "PC"},
                               {"chords": "G7 | F7 | C7 | G7 C7", "cadence": "PAC"}]}}   # turnaround V7 in bar 12
    return staged.facts(lyr), a


def test_templates_data():
    t = TEMPLATES["twelve_bar_aab"]
    assert t.lines == (4, 4, 4) and t.groups == ("A", "A", "B") and t.same_melody_new_chords == ((0, 1),)
    assert len(t.degrees) == 12 and set(t.degrees[1]) == {"IV7", "I7"} and set(t.degrees[11]) == {"I7", "V7"}
    assert TEMPLATES["aaba_32"].lines == (8, 8, 8, 8) and TEMPLATES["aaba_32"].section_keys == {2: "any"}
    assert TEMPLATES["vamp_16_aabb"].groups == ("A", "A", "B", "B")
    assert TEMPLATES["free"].degrees is None
    assert styles.COMMON_PRACTICE.form.templates == frozenset({"free"})
    assert styles.COMMON_PRACTICE.form.phrase_types == frozenset({"period"})
    assert styles.COMMON_PRACTICE.form.hypermeter is None


def test_blues_aab_plan_passes(tmp_path):
    L, a = aab(tmp_path)
    with form_style():
        assert staged.validate_plan(L, a) == []


def test_blues_aab_harmony_passes_under_the_template(tmp_path):
    L, a = aab(tmp_path)
    with form_style():
        assert staged.validate_harmony(L, a) == []


def test_same_artifacts_with_free_template_fail_with_todays_message(tmp_path):
    L, a = aab(tmp_path)
    a["plan"]["template"] = "free"
    with form_style():
        assert "lines 1 and 2 share melody A: their chords must match (a primed variant may change only the last " \
               "bar)" in staged.validate_harmony(L, a)


def test_unknown_template(tmp_path):
    L, a = aab(tmp_path)
    a["plan"]["template"] = "rondo"
    with form_style():
        assert "template must be one of ['free', 'twelve_bar_aab'] in the test_form style" \
            in staged.validate_plan(L, a)
    a["plan"]["template"] = "twelve_bar_aab"
    del a["style"]
    assert "template must be one of ['free'] in the common_practice style" in staged.validate_plan(L, a)


def test_template_fixes_bars_and_groups(tmp_path):
    L, a = aab(tmp_path)
    with form_style():
        b = copy.deepcopy(a)
        b["plan"]["lines"][2]["bars"] = 3
        assert "line 3: the twelve_bar_aab template gives this line 4 bars" in staged.validate_plan(L, b)
        b = copy.deepcopy(a)
        b["plan"]["lines"][2]["group"] = "A''"
        assert any("the twelve_bar_aab template groups its lines A A B" in v for v in staged.validate_plan(L, b))


def test_template_degrees(tmp_path):
    L, a = aab(tmp_path)
    with form_style():
        a["harmony"]["lines"][2]["chords"] = "G7 | G7 | C7 | G7 C7"     # bar 10 must be IV7
        assert "line 3, bar 2: the twelve_bar_aab template wants IV7 here, not G7 (V7)" \
            in staged.validate_harmony(L, a)


def sentence(tmp_path):
    lyr = tmp_path / "s.en.txt"
    lyr.write_text("lang: en\n[verse]\nThe l+ight,\nThe n+ight,\nThe w+ind is c+old a-g+ain.\n", encoding="utf-8")
    a = {"plan": {"meter": "4/4", "key": "C", "bpm": 90, "climax_line": 3,
                  "lines": [{"bars": 1, "group": "A", "phrase": "sentence"}, {"bars": 1, "group": "A'"},
                            {"bars": 2, "group": "B"}]}}
    return staged.facts(lyr), a


def test_sentence_declared_lines_check(tmp_path):
    L, a = sentence(tmp_path)
    assert "line 1: phrase must be one of ['period'] in the common_practice style" in staged.validate_plan(L, a)
    with form_style(phrase_types=frozenset({"period", "sentence"})):
        a["style"] = "test_form"
        assert not any("sentence" in v or "phrase" in v for v in staged.validate_plan(L, a))
        b = copy.deepcopy(a)
        b["plan"]["lines"][2]["bars"] = 1
        assert any("line 1: a sentence is three lines of 1 + 1 + 2 bars" in v for v in staged.validate_plan(L, b))
        b = copy.deepcopy(a)
        b["plan"]["lines"][1]["group"] = "B"
        assert any("line 1: a sentence is a a' b" in v for v in staged.validate_plan(L, b))


def test_period_declared(tmp_path):
    L, a = sentence(tmp_path)
    a["plan"]["lines"][0]["phrase"] = "period"      # A then A' of the same length: a period
    assert not any("period" in v for v in staged.validate_plan(L, a))
    a["plan"]["lines"][1]["group"] = "B"
    assert any("line 1: a period is A then A'" in v for v in staged.validate_plan(L, a))


def test_hypermeter_flags_an_arrival_in_bar_3(tmp_path):
    """Line 1 arrives on C7 in its bar 3 (F7 | C7 C7): bar 3 of a 4-bar group, not its last bar."""
    L, a = aab(tmp_path)
    with form_style(hypermeter=4):
        v = staged.validate_harmony(L, a)
        assert "line 1: the cadence arrives in bar 3 of a 4-bar group; arrivals fall in a group's last bar" in v
        assert not any(x.startswith("line 3: the cadence arrives") for x in v)   # G7 C7 in bar 12


def test_hypermeter_is_a_score_in_a_free_plan(tmp_path):
    L, a = aab(tmp_path)
    a["plan"]["template"] = "free"
    with form_style(hypermeter=4):
        assert not any("cadence arrives in bar" in v for v in staged.validate_harmony(L, a))


def test_hypermeter_fit_score(tmp_path):
    import json
    from scripts.music_spec import compose
    from scripts.music_spec.score_spec import HELD_OUT, harmony_scores
    from scripts.music_spec.spec import load_draft
    lyr = tmp_path / "t.en.txt"
    lyr.write_text("lang: en\n[verse]\nThe l+ight is l+ow.\nThe n+ight is sl+ow.\n", encoding="utf-8")

    def draft(style, chords):
        text = (f"meter: 4/4\nkey: C\nbpm: 80\nlyrics: {lyr}\nstyle: {style}\n% verse\nchords: {chords}\n"
                "the:E4:2 light:G4:2 is:C5:4 low:B4:24\nthe:A4:2 night:F4:2 is:D4:4 slow:C4:24\n")
        abc, side = compose.build(text)
        (tmp_path / "d.abc").write_text(abc, encoding="utf-8")
        (tmp_path / "d.lyrics.json").write_text(json.dumps(side, ensure_ascii=False), encoding="utf-8")
        return load_draft(tmp_path / "d.abc")
    assert "hypermeter_fit" not in harmony_scores(draft("common_practice", "C | G | G | G | C | G7 | C | C"))
    with form_style(hypermeter=4):
        # each line holds its last note to bar 4 / bar 8. Here line 1 arrives on G in bar 2 and line 2 on C in bar 7
        # (bar 3 of the second group): neither in a group's last bar
        s = harmony_scores(draft("test_form", "C | G | G | G | C | G7 | C | C"))
        assert s["hypermeter_fit"] == 0.0 and "hypermeter_fit" in HELD_OUT
        s = harmony_scores(draft("test_form", "C | C | C | G | C | C | G7 | C"))
        assert s["hypermeter_fit"] == 1.0
