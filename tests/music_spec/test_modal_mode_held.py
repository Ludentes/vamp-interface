"""Task 50 fix round 1: in modal_soul_jazz a declared mode is held (the vamp chords' roots and thirds and the
melody's strong-position notes come from the mode's collection), and a refrain shares its music across sections.
Root cause of the gap (exp_output/fundamentals_acceptance/modal/report.md, *Fix round 1*): the harmony stage checked
chord kinds only (Gb7 and Db7 are menu colour chords), and the surface stage judged a melody note against the chord
alone (Db is a chord tone of Db7), never against the mode's collection."""
import copy
import dataclasses
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tests" / "music_spec"))

from test_new_styles import DORIAN_VAMP_16, all_stages  # noqa: E402

from scripts.music_spec.styles import MODAL_SOUL_JAZZ, STYLES, check_profile  # noqa: E402


def _with(chord_line3, skeleton3, pitches3):
    a = copy.deepcopy(DORIAN_VAMP_16)
    for i in (2, 3):
        a["harmony"]["lines"][i]["chords"] = chord_line3
        a["skeleton"]["lines"][i]["notes"] = skeleton3
        a["surface"]["lines"][i]["pitches"] = pitches3
    return a


def test_baseline_in_mode_passes():
    assert all_stages(_with("Bb7 | Gm7 | Eb | Fm7", "Ab4 | Bb4 | Bb4 | C5", "Ab4 Bb4 Ab4 Bb4 F4 Bb4 C5"),
                      "modal_soul_jazz") == {}


def test_flat_two_vamp_chord_is_off_mode():
    out = all_stages(_with("Gb7 | Gm7 | Eb | Fm7", "Ab4 | Bb4 | Bb4 | C5", "Ab4 Bb4 Ab4 Bb4 F4 Bb4 C5"),
                     "modal_soul_jazz")
    assert any("Gb7" in v and "F dorian" in v for v in out["harmony"]), out


def test_flat_six_dominant_is_off_mode():
    out = all_stages(_with("Db7 | Gm7 | Eb | Fm7", "Ab4 | Bb4 | Bb4 | C5", "Ab4 Bb4 Ab4 Bb4 F4 Bb4 C5"),
                     "modal_soul_jazz")
    assert any("Db7" in v for v in out["harmony"]), out


def test_avoided_degree_on_a_downbeat_is_a_violation():
    a = _with("Bb7 | Gm7 | Eb | Fm7", "Ab4 | Bb4 | Bb4 | C5", "Ab4 Bb4 Ab4 Db5 F4 Bb4 C5")   # Db5 on bar 2's downbeat
    out = all_stages(a, "modal_soul_jazz")
    assert any("Db5" in v and "F dorian" in v for v in out.get("surface", [])), out


def test_weak_position_chromatic_passing_note_passes():
    """Db5 is an upper neighbour on a weak (offbeat eighth) position: allowed."""
    a = _with("Bb7 | Gm7 | Eb | Fm7", "Ab4 | Bb4 | Bb4 | C5", "Ab4 C5 Db5 C5 Bb4 F4 Bb4 C5")
    for i in (2, 3):
        a["rhythm"]["lines"][i]["rhythm"] = "~2 2 1 1 2 | 4 4 | 4 12"
    out = all_stages(a, "modal_soul_jazz")
    assert not any("F dorian" in v for vs in out.values() for v in vs), out


def test_other_styles_unchanged():
    assert all(not STYLES[n].hold_mode for n in STYLES if n != "modal_soul_jazz")
    assert MODAL_SOUL_JAZZ.hold_mode and check_profile(MODAL_SOUL_JAZZ) == []
    assert dataclasses.replace(MODAL_SOUL_JAZZ, hold_mode=False).hold_mode is False


REFRAIN_LYRICS = ("[one]\nThe l+ight is l+ow on the r+iv-er,\nUm-ka is l+ight and s+ound.\n"
                  "[two]\nThe n+ight is l+ong on the h+ill,\nUm-ka is l+ight and s+ound.\n")


def _refrain_plan(groups, style="modal_soul_jazz"):
    from scripts.music_spec import staged
    import tempfile
    lyr = Path(tempfile.mkdtemp()) / "r.en.txt"
    lyr.write_text("lang: en\n" + REFRAIN_LYRICS, encoding="utf-8")
    lines = staged.facts(lyr)
    a = {"style": style, "plan": {"meter": "4/4", "key": "F dorian" if style == "modal_soul_jazz" else "F", "bpm": 100, "climax_line": 1,
                                  "lines": [{"bars": 4, "group": g} for g in groups]}}
    return staged.validate_plan(lines, a)


def test_refrain_must_share_one_melody_letter():
    v = _refrain_plan(["A", "B", "A'", "C"])
    assert any("lines 2 and 4 have the same words (a refrain)" in x for x in v), v


def test_refrain_with_the_same_letter_passes_the_rule():
    assert not any("refrain" in x for x in _refrain_plan(["A", "B", "A'", "B"]))


def test_refrain_rule_is_off_in_other_styles():
    assert not any("refrain" in x for x in _refrain_plan(["A", "B", "A'", "C"], "common_practice"))


def test_refrain_closing_a_section_and_the_song_may_share_a_letter():
    """The same refrain ends chorus one ("closes") and the song ("ends the song"): one melody, no variant needed."""
    v = _refrain_plan(["A", "B", "A'", "B"])
    assert not any("end differently" in x for x in v), v
    v = _refrain_plan(["A", "B", "A'", "B"], "common_practice")
    assert any("end differently" in x for x in v), v


def test_sharp_nine_dominants_are_flagged_by_their_third():
    """D7#9 and C7#9 in F dorian: the third is F# / E (major third), not the #9 (review: the third was taken by
    interval guessing, root+3 before root+4)."""
    for sym in ("D7#9", "C7#9", "D7", "C7"):
        a = _with(f"{sym} | Gm7 | Eb | Fm7", "Ab4 | Bb4 | Bb4 | C5", "Ab4 Bb4 Ab4 Bb4 F4 Bb4 C5")
        out = all_stages(a, "modal_soul_jazz")
        assert any(sym in v and "third" in v for v in out.get("harmony", [])), (sym, out)


def test_refrain_mid_section_with_a_comma_that_also_ends_the_song():
    """The refrain is line 2 (mid-section, ends with a comma) and line 5 (ends the song): one letter, so one
    cadence, and the last line must be i-held. Before the fix a comma line mid-section could not take i-held, so no
    plan passed (re-review 2)."""
    from scripts.music_spec import staged
    import tempfile
    txt = ("lang: en\n[one]\nThe l+ight is l+ow on the r+iv-er,\nUm-ka is l+ight and s+ound,\n"
           "The r+oad is c+old be-l+ow us.\n[two]\nThe n+ight is l+ong on the h+ill.\n"
           "Um-ka is l+ight and s+ound,\n")
    lyr = Path(tempfile.mkdtemp()) / "r.en.txt"
    lyr.write_text(txt, encoding="utf-8")
    lines = staged.facts(lyr)
    groups = ["A", "B", "C", "D", "B"]
    plan = {"meter": "4/4", "key": "F dorian", "bpm": 100, "climax_line": 1,
            "lines": [{"bars": 2, "group": g} for g in groups]}
    a = {"style": "modal_soul_jazz", "plan": plan}
    assert not any("refrain" in x or "end differently" in x for x in staged.validate_plan(lines, a))
    bb = {"chords": "Bb7 | Fm7", "cadence": "IV7-i"}
    held = {"chords": "Fm7 | Fm7", "cadence": "i-held"}
    a["harmony"] = {"lines": [dict(bb), dict(held), dict(held), dict(held), dict(held)]}
    v = staged.validate_harmony(lines, a)
    assert not any("ends with a comma" in x for x in v), v
    # a comma line that is not the refrain still may not close
    a["harmony"]["lines"][0] = dict(held)
    assert any("line 1 ends with a comma" in x for x in staged.validate_harmony(lines, a))
