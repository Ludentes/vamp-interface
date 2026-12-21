"""Stage validators read chords through harmony (composer-fundamentals design, *Stage validators*; plan Task 13).
Audit p1 cases as literal artifacts.

Run: /home/newub/w/vamp-interface/.venv-music/bin/python -I -m pytest tests/music_spec/test_staged_harmony.py -q
"""
import copy
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.music_spec import staged  # noqa: E402
from scripts.music_spec import style_regression as R  # noqa: E402
from scripts.music_spec.harmony import KeySpec  # noqa: E402
from scripts.music_spec.staged import STAGES, validate_harmony, validate_plan, validate_surface  # noqa: E402

LYR4 = "lang: en\n[verse]\nThe l+ight is l+ow,\nThe n+ight is l+ong.\nThe w+ind is c+old,\nThe st+ar is g+old.\n"
LYR2 = "lang: en\n[verse]\nThe l+ight is l+ow,\nThe n+ight is l+ong.\n"
LYR8 = LYR4 + "[chorus]\nThe s+ea is bl+ue,\nThe s+ky is tr+ue.\nThe d+ay is n+ew,\nThe w+ay is th+rough.\n"
LYR_AABA = ("lang: en\n[verse]\nThe l+ight is l+ow,\n[chorus]\nThe n+ight is l+ong,\n[bridge]\nThe w+ind is c+old,\n"
            "[outro]\nThe st+ar is g+old.\n")
V3F_SET = REPO / "exp_output/final_v3/staged/v3_en_c1f/artifacts.json"
SNAP = {p: json.loads((REPO / f"tests/music_spec/snapshots/style_regression_{p}.json").read_text(encoding="utf-8"))
        for p in ("validators",)}


def facts(tmp_path, text, name="l.en.txt"):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return staged.facts(p)


@pytest.fixture
def lines4(tmp_path):
    return facts(tmp_path, LYR4)


@pytest.fixture
def lines2(tmp_path):
    return facts(tmp_path, LYR2)


@pytest.fixture
def lines8(tmp_path):
    return facts(tmp_path, LYR8)


@pytest.fixture
def lines_aaba(tmp_path):
    return facts(tmp_path, LYR_AABA)


def arts(first_line_chords, cadence="HC"):
    """Four two-bar lines A B A B' in C: line 1 (and its repeat, line 3) carries the chords under test."""
    return {"plan": {"meter": "4/4", "key": "C", "bpm": 80, "climax_line": 1,
                     "lines": [{"bars": 2, "group": g} for g in ("A", "B", "A", "B'")]},
            "harmony": {"lines": [{"chords": first_line_chords, "cadence": cadence},
                                  {"chords": "F G7 | C", "cadence": "PAC"},
                                  {"chords": first_line_chords, "cadence": cadence},
                                  {"chords": "F G7 | C", "cadence": "PAC"}]}}


def two_line_surface(line1_chords, line1_skeleton, line1_pitches):
    """Two lines A A' in C; line 2 is C Ab7 | G7 C with a clean surface."""
    return {"plan": {"meter": "4/4", "key": "C", "bpm": 80, "climax_line": 1,
                     "lines": [{"bars": 2, "group": "A"}, {"bars": 2, "group": "A'"}]},
            "harmony": {"lines": [{"chords": line1_chords, "cadence": "HC"},
                                  {"chords": "C Ab7 | G7 C", "cadence": "PAC"}]},
            "skeleton": {"lines": [{"notes": line1_skeleton}, {"notes": "E4 F#4 | D4 C4"}]},
            "rhythm": {"lines": [{"rhythm": "~2 2 2 2 | 6 ~2"}, {"rhythm": "~2 2 2 2 | 4 _4"}]},
            "surface": {"lines": [{"pitches": line1_pitches}, {"pitches": "E4 F#4 C4 D4 C4"}]}}


def ger6_arts():          # F# over Ab7 (a German sixth before V) rising to G: outward, not a falling seventh
    return two_line_surface("C Ab7 | G", "E4 F#4 | G4", "E4 F#4 F#4 G4")


def g13_arts(up: bool):   # F, the seventh of G13, rising to G or falling to E over C (handbook gap L6)
    return two_line_surface("C G13 | C", "E4 F4 | G4" if up else "E4 F4 | E4", "E4 F4 F4 " + ("G4" if up else "E4"))


def plan_with_key_on_line(n):
    a = arts("C A7 | Dm G7")
    p = copy.deepcopy(a["plan"])
    p["lines"] = [{"bars": 2, "group": g} for g in ("A", "B", "A", "B'", "C", "D", "C", "D'")]
    p["lines"][n - 1]["key"] = "G"
    return {"plan": p}


def aaba_arts(bridge_key=None):
    a = {"plan": {"meter": "4/4", "key": "C", "bpm": 80, "climax_line": 3,
                  "lines": [{"bars": 2, "group": "A"}, {"bars": 2, "group": "A'"}, {"bars": 2, "group": "B"},
                            {"bars": 2, "group": "A'"}]},
         "harmony": {"lines": [{"chords": "C | G7", "cadence": "HC"}, {"chords": "C | G7 C", "cadence": "PAC"},
                               {"chords": "F Bb | C7 F", "cadence": "PAC"}, {"chords": "C | G7 C", "cadence": "PAC"}]}}
    if bridge_key:   # a declared key holds until the next one: the last A section declares the home key again
        a["plan"]["lines"][2]["key"] = bridge_key
        a["plan"]["lines"][3]["key"] = "C"
    return a


def test_secondary_dominant_line_passes(lines4):
    assert validate_harmony(lines4, arts("C A7 | Dm G7")) == []


def test_unconfirmed_applied_named(lines4):
    v = validate_harmony(lines4, arts("C D7 | C G7"))
    assert any("line 1: D7 is V7/V: it should go to G" in x for x in v), v


def test_ger6_resolving_outward_passes(lines2):
    assert validate_surface(lines2, ger6_arts()) == []   # old false flag gone


def test_seventh_of_g13_must_fall(lines2):
    assert any("seventh of G13" in v for v in validate_surface(lines2, g13_arts(up=True)))
    assert not any("seventh of G13" in v for v in validate_surface(lines2, g13_arts(up=False)))


def test_section_key_only_at_section_start(lines8):
    assert any("key change goes at a section start" in v for v in validate_plan(lines8, plan_with_key_on_line(3)))
    assert not any("key change" in v for v in validate_plan(lines8, plan_with_key_on_line(5)))


def test_line_key(lines8):
    a = plan_with_key_on_line(5)
    assert staged.line_key(a, 3) == KeySpec("C", "major") and staged.line_key(a, 7) == KeySpec("G", "major")


def test_plan_accepts_a_mode(lines8, monkeypatch):
    """A mode parses as a key (Task 13); since Task 29 the style's `modes` decides whether the plan may use it:
    common practice keeps major and minor (spec *Style as data*), a style listing dorian accepts it."""
    import dataclasses
    from scripts.music_spec import styles
    a = plan_with_key_on_line(5)
    a["plan"]["key"] = "D dorian"
    assert [v for v in validate_plan(lines8, a) if "key" in v] == \
        ["key 'D dorian': mode dorian is not among the common_practice style's modes ['major', 'minor']"]
    monkeypatch.setitem(styles.STYLES, "with_dorian", dataclasses.replace(
        styles.COMMON_PRACTICE, name="with_dorian", modes=frozenset({"major", "minor", "dorian"})))
    a["style"] = "with_dorian"
    assert not any("key" in v for v in validate_plan(lines8, a))


def test_aaba_bridge_in_iv_passes(lines_aaba):
    assert validate_harmony(lines_aaba, aaba_arts(bridge_key="F")) == []


def test_assemble_writes_the_section_key(lines_aaba, tmp_path):
    a = aaba_arts(bridge_key="F")
    text = "\n".join(["% bridge", "key: F", "chords: F Bb | C7 F"])
    a.update(skeleton={"lines": [{"notes": "E4 | D4"}, {"notes": "E4 | D4 C4"}, {"notes": "A4 Bb4 | G4 F4"},
                                 {"notes": "E4 | D4 C4"}]},
             rhythm={"lines": [{"rhythm": "~2 2 2 2 | 6 ~2"}] * 4},
             surface={"lines": [{"pitches": "E4 E4 E4 D4"}, {"pitches": "E4 E4 D4 C4"},
                                {"pitches": "A4 Bb4 G4 F4"}, {"pitches": "E4 E4 D4 C4"}]})
    out = staged.assemble(lines_aaba, a, "l.en.txt")
    assert text in out and "Bb4" in out


def test_old_artifacts_read_as_before():    # an existing v3 artifact set: same verdicts as the snapshot
    assert {s: R.validate_set(V3F_SET)[s] for s in STAGES} == SNAP["validators"][str(V3F_SET.relative_to(REPO))]
