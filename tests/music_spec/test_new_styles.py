"""The three new profiles as style data: blues, jazz_standard and modal_soul_jazz (composer-fundamentals design,
*New profiles* and *Acceptance tests (style and form)*; plan Task 31). Literal artifacts after the design audit's probe
p3 (`exp_output/composer_fundamentals/probes/p3_form_modal.py`); lyrics are short synthetic lines (no names).
"""
import copy
import dataclasses
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.music_spec import compose, staged  # noqa: E402
from scripts.music_spec.harmony import analyse, parse_key  # noqa: E402
from scripts.music_spec.score_spec import gates  # noqa: E402
from scripts.music_spec.spec import load_draft  # noqa: E402
from scripts.music_spec.styles import (BLUES, COMMON_PRACTICE, JAZZ_STANDARD, MODAL_SOUL_JAZZ, STYLES,  # noqa: E402
                                       MenuEntry, check_profile)

# ---- fixtures ---------------------------------------------------------------------------------------------------

AAB_LYRICS = ("[verse]\nI w+oke up th+is m+orn-ing\nI w+oke up th+is m+orn-ing\n"
              "The s+un was g+one a-w+ay.\n")
BLUES_AAB = {
    "lyrics": AAB_LYRICS,
    "plan": {"meter": "4/4", "key": "C", "bpm": 90, "climax_line": 3, "template": "twelve_bar_aab",
             "lines": [{"bars": 4, "group": "A"}, {"bars": 4, "group": "A'"}, {"bars": 4, "group": "B"}]},
    "harmony": {"lines": [{"chords": "C7 | F7 | C7 | C7", "cadence": "PC"},       # quick-IV in bar 2
                          {"chords": "F7 | F7 | C7 | C7", "cadence": "PC"},       # line 2: melody A over IV7
                          {"chords": "G7 | F7 | C7 | G7 C7", "cadence": "PAC"}]},
    "skeleton": {"lines": [{"notes": "G4 | Eb4 | E4 | C4"}, {"notes": "G4 | Eb4 | E4 | C4"},
                           {"notes": "G4 | A4 | G4 | D4 C4"}]},
    "rhythm": {"lines": [{"rhythm": "~2 2 2 2 | 8 | 4 12"}, {"rhythm": "~2 2 2 2 | 8 | 4 12"},
                         {"rhythm": "~2 2 2 2 | 4 4 | 8 | _4 _4"}]},
    "surface": {"lines": [{"pitches": "G4 A4 G4 Eb4 E4 C4"},       # b3 (Eb, IV7's seventh) rising to 3
                          {"pitches": "G4 A4 G4 Eb4 E4 C4"},       # the same melody over IV7
                          {"pitches": "G4 B4 A4 A4 F4 G4 D4 C4"}]}}

V16_LYRICS = ("[verse]\nThe l+ight is l+ow on the r+iv-er,\nThe n+ight is l+ong on the h+ill,\n"
              "[chorus]\nThe r+oad is c+old be-l+ow us,\nThe w+ind is r+ough and st+ill.\n")
DORIAN_VAMP_16 = {
    "lyrics": V16_LYRICS,
    "plan": {"meter": "4/4", "key": "F dorian", "bpm": 100, "climax_line": 3, "template": "vamp_16_aabb",
             "lines": [{"bars": 4, "group": "A"}, {"bars": 4, "group": "A'"}, {"bars": 4, "group": "B"},
                       {"bars": 4, "group": "B'"}]},
    "harmony": {"lines": [{"chords": "Fm7 | | Bb7 | Fm7", "cadence": "IV7-i"},    # bar 2 holds i7
                          {"chords": "Fm7 | | Bb7 | Fm7", "cadence": "IV7-i"},
                          {"chords": "Bb7 | Gm7 | Eb | Fm7", "cadence": "bVII-i"},  # IV7, ii7, bVII (all in the mode)
                          {"chords": "Bb7 | Gm7 | Eb | Fm7", "cadence": "i-held"}]},
    "skeleton": {"lines": [{"notes": "Ab4 | | Ab4 | Ab4"}, {"notes": "Ab4 | | Ab4 | Ab4"},
                           {"notes": "Ab4 | Bb4 | Bb4 | C5"}, {"notes": "Ab4 | Bb4 | Bb4 | C5"}]},
    "rhythm": {"lines": [{"rhythm": "~2 2 2 2 | 4 2 2 | 4 12"}, {"rhythm": "~2 2 2 2 | 4 2 2 | 16"},
                         {"rhythm": "~2 2 2 2 | 4 4 | 4 12"}, {"rhythm": "~2 2 2 2 | 4 4 | 8 | _8"}]},
    "surface": {"lines": [{"pitches": "Ab4 C5 Bb4 Ab4 G4 F4 Ab4 Ab4"},
                          {"pitches": "Ab4 C5 Bb4 Ab4 G4 F4 Ab4"},
                          {"pitches": "Ab4 Bb4 Ab4 Bb4 F4 Bb4 C5"},
                          {"pitches": "Ab4 Bb4 Ab4 Bb4 F4 Bb4 C5"}]}}

CHORD_SALAD = copy.deepcopy(DORIAN_VAMP_16)
CHORD_SALAD["harmony"] = {"lines": [{"chords": "Fm7 | A7 | Emaj7 | Fm7", "cadence": "IV7-i"},
                                    {"chords": "Fm7 | A7 | Emaj7 | Fm7", "cadence": "IV7-i"},
                                    {"chords": "B7 | Gbm | E7 | Fm7", "cadence": "bVII-i"},
                                    {"chords": "B7 | Gbm | E7 | Fm7", "cadence": "i-held"}]}

AABA_LYRICS = ("[verse]\nThe l+ight is l+ow and the n+ight is l+ong,\nThe r+oad is c+old and the w+ind is str+ong,\n"
               "[bridge]\nAnd s+o we w+alk a-l+ong the sh+ore,\n[verse]\nThe l+ight is l+ow and the s+ong is d+one.\n")
_A_CHORDS = "Cmaj7 | Am7 | Dm7 | G7 | Em7 | A7 | Dm7 | "
_A_RHYTHM = "~2 2 4 | _4 2 ~2 | 4 2 2 | 4 ~2 2 | 8 | _8 | _8 | "
_A_PITCHES = "E4 G4 E4 C4 F4 E4 D4 F4 E4 E4 G4 F4 "
AABA_BRIDGE_DECLARED = {
    "lyrics": AABA_LYRICS,
    "plan": {"meter": "4/4", "key": "C", "bpm": 120, "climax_line": 3, "template": "aaba_32",
             "lines": [{"bars": 8, "group": "A"}, {"bars": 8, "group": "A'"}, {"bars": 8, "group": "B", "key": "F"},
                       {"bars": 8, "group": "A''", "key": "C"}]},
    "harmony": {"lines": [{"chords": _A_CHORDS + "G7", "cadence": "HC"},
                          {"chords": _A_CHORDS + "G7 C6", "cadence": "ii-V-I"},
                          {"chords": "Fmaj7 | Dm7 | Gm7 | C7 | Fmaj7 | Dm7 | Gm7 | C7", "cadence": "HC"},   # in F
                          {"chords": _A_CHORDS + "G7 C6", "cadence": "ii-V-I"}]},
    "skeleton": {"lines": [{"notes": "E4 | E4 | F4 | F4 | E4 | G4 | F4 | D4"},
                           {"notes": "E4 | E4 | F4 | F4 | E4 | G4 | F4 | D4 C4"},
                           {"notes": "A4 | A4 | Bb4 | Bb4 | A4 | A4 | Bb4 | G4"},
                           {"notes": "E4 | E4 | F4 | F4 | E4 | G4 | F4 | D4 C4"}]},
    "rhythm": {"lines": [{"rhythm": _A_RHYTHM + "_4 ~4"}, {"rhythm": _A_RHYTHM + "_4 _4"},
                         {"rhythm": "~2 2 4 | _4 2 ~2 | 6 2 | 4 ~2 2 | 8 | _8 | _8 | _4 ~4"},
                         {"rhythm": _A_RHYTHM + "_4 _4"}]},
    "surface": {"lines": [{"pitches": _A_PITCHES + "D4"}, {"pitches": _A_PITCHES + "D4 C4"},
                          {"pitches": "A4 C5 A4 F4 Bb4 A4 Bb4 A4 A4 C5 Bb4 G4"},
                          {"pitches": _A_PITCHES + "D4 C4"}]}}
AABA_BRIDGE_UNDECLARED = copy.deepcopy(AABA_BRIDGE_DECLARED)
for _l in AABA_BRIDGE_UNDECLARED["plan"]["lines"]:
    _l.pop("key", None)

JAZZ_UNRESOLVED_D7 = copy.deepcopy(AABA_BRIDGE_DECLARED)
for _i, _end in ((0, "G7"), (1, "G7 C6"), (3, "G7 C6")):     # D7 goes to F, not to G
    JAZZ_UNRESOLVED_D7["harmony"]["lines"][_i]["chords"] = "Cmaj7 | D7 | Fmaj7 | G7 | Em7 | A7 | Dm7 | " + _end

BLUES_WITH_A7_DM = copy.deepcopy(BLUES_AAB)
BLUES_WITH_A7_DM["harmony"]["lines"][2]["chords"] = "A7 | Dm | C7 | G7 C7"


def all_stages(artifacts: dict, style: str, tmp_path=None, keep_going=False) -> dict[str, list[str]]:
    """The violations of every stage (non-empty stages only), run in order over the same artifacts; stops at the
    first failing stage (a later stage builds on it) unless keep_going."""
    import tempfile
    d = Path(tempfile.mkdtemp()) if tmp_path is None else tmp_path
    lyr = d / "song.en.txt"
    lyr.write_text("lang: en\n" + artifacts["lyrics"], encoding="utf-8")
    lines = staged.facts(lyr)
    a = {k: v for k, v in artifacts.items() if k != "lyrics"}
    a["style"] = style
    out = {}
    for name, f in staged.VALIDATORS.items():
        if name not in a:
            break
        v = f(lines, a)
        if v:
            out[name] = v
            if not keep_going:
                break   # a later stage builds on this one
    return out


def lead_draft(tmp_path, style, key, chords, line1, line2):
    lyr = tmp_path / "t.en.txt"
    lyr.write_text("lang: en\n[verse]\nThe l+ight is l+ow.\nThe n+ight is sl+ow.\n", encoding="utf-8")
    text = (f"meter: 4/4\nkey: {key}\nbpm: 90\nlyrics: {lyr}\nstyle: {style}\n% verse\nchords: {chords}\n"
            f"{line1}\n{line2}\n")
    abc, side = compose.build(text)
    (tmp_path / "d.abc").write_text(abc, encoding="utf-8")
    (tmp_path / "d.lyrics.json").write_text(json.dumps(side, ensure_ascii=False), encoding="utf-8")
    return load_draft(tmp_path / "d.abc")


def blues_draft(tmp_path, style="blues"):
    """A held b3 (Eb) over I7 ends the stanza: 75 % in key under common practice, where the blue note is outside the
    chord and the key."""
    return lead_draft(tmp_path, style, "C", "C7 | F7 | C7 | C7",
                      "the:E4:2 light:G4:2 is:A4:4 low:A4:8", "the:Bb4:2 night:A4:2 is:G4:4 slow:Eb4:8")


# ---- tests -----------------------------------------------------------------------------------------------------

def test_profiles_registered_and_load():
    for st in (BLUES, JAZZ_STANDARD, MODAL_SOUL_JAZZ):
        assert STYLES[st.name] is st and check_profile(st) == []
    assert MODAL_SOUL_JAZZ.name == "modal_soul_jazz"


def test_blues_aab_stanza_passes():
    assert all_stages(BLUES_AAB, "blues") == {}


def test_blues_stanza_fails_common_practice():
    """The same stanza under common practice: the plan may not name the template, and harmony reads the blues I7 and
    IV7 as applied chords that miss their targets (today's messages). Not "chords must match": validate_harmony
    reports per-line problems first and stops there, so the group rule is not reached (that message is pinned for a
    free-template plan in test_form.test_same_artifacts_with_free_template_fail_with_todays_message)."""
    out = all_stages(BLUES_AAB, "common_practice", keep_going=True)
    assert "template must be one of ['free'] in the common_practice style" in out["plan"]
    assert "line 1: F7 is V7/bVII: it should go to Bb (or to another applied chord)" in out["harmony"]


def test_blues_g3_passes(tmp_path):
    assert gates(blues_draft(tmp_path))["G3_key"] is None
    assert gates(blues_draft(tmp_path, "common_practice"))["G3_key"] == "only 75% of vocal duration in C"


def test_dorian_vamp_passes():
    assert all_stages(DORIAN_VAMP_16, "modal_soul_jazz") == {}     # no PAC needed


def test_dorian_vamp_g3_passes(tmp_path):
    d = lead_draft(tmp_path, "modal_soul_jazz", "F dorian", "Fm7 | Fm7 | Bb7 | Fm7",
                   "the:C4:2 light:F4:2 is:Ab4:4 low:G4:8", "the:D4:2 night:Eb4:2 is:F4:4 slow:F4:8")
    assert gates(d)["G3_key"] is None


def test_dorian_colour_shape_is_rejected():   # the old backlog shape i7, bVI7, vi7, i7 leaves the held mode
    a = copy.deepcopy(DORIAN_VAMP_16)
    for k in (2, 3):
        a["harmony"]["lines"][k]["chords"] = "Fm7 | Db7 | Dm7 | Fm7"
    out = all_stages(a, "modal_soul_jazz")
    assert any("Db7" in v for v in out["harmony"]), out


def test_chord_salad_still_fails():
    assert all_stages(CHORD_SALAD, "modal_soul_jazz")["harmony"]


def test_aaba_bridge_in_iv_passes():
    assert all_stages(AABA_BRIDGE_DECLARED, "jazz_standard") == {}


def test_undeclared_bridge_fails_with_applied_message():
    assert any("should go to" in v for v in all_stages(AABA_BRIDGE_UNDECLARED, "jazz_standard")["harmony"])


def test_jazz_applied_menu_is_permission_only():
    assert any("D7 is V7/V" in v for v in all_stages(JAZZ_UNRESOLVED_D7, "jazz_standard")["harmony"])


def test_jazz_ii_v_i_needs_the_ii():
    """Cadence.pre_approach: the ii–V–I reads two back (the predominant before the dominant)."""
    a = copy.deepcopy(AABA_BRIDGE_DECLARED)
    for i in (1, 3):
        a["harmony"]["lines"][i]["chords"] = "Cmaj7 | Am7 | Dm7 | G7 | Em7 | A7 | A7 | G7 C6"
    assert any("a ii-V-I needs" in v for v in all_stages(a, "jazz_standard")["harmony"])
    prog = analyse(["Dm7", "G7", "C6"], parse_key("C"), JAZZ_STANDARD)
    assert prog.cadence_at(2, JAZZ_STANDARD) == "ii-V-I"
    assert analyse(["Em7", "G7", "C6"], parse_key("C"), JAZZ_STANDARD).cadence_at(2, JAZZ_STANDARD) == "PAC"


def test_blues_sevenths_stable():              # F10: I7's seventh (Bb) has no falling duty in blues
    t = analyse(["C7", "F7"], parse_key("C"), BLUES).tendencies(0)
    assert not any(x.pc == 10 and x.direction == -1 for x in t)


def test_blues_names_a_chord_outside_its_kinds():   # F7: allowed_kinds, not chord_menu
    assert any("not among the blues style's chord kinds" in v for v in all_stages(BLUES_WITH_A7_DM, "blues")["harmony"])


def test_profile_data():
    assert BLUES.blue_notes == {"major": (3, 6, 10)} and BLUES.allowed_kinds == frozenset({"diatonic"})
    assert not BLUES.deceptive and not BLUES.open_line_required and BLUES.feel == "shuffle"
    assert BLUES.texture == "blues_shuffle" and BLUES.meters == frozenset({"4/4"})
    assert BLUES.syncopation.push_offsets == (1.0,) and BLUES.syncopation.max_push_share == 0.3
    assert "twelve_bar_aab" in BLUES.form.templates
    assert JAZZ_STANDARD.modes == frozenset({"major", "minor"}) and JAZZ_STANDARD.chord_scales
    assert "modal" not in JAZZ_STANDARD.allowed_kinds and "aaba_32" in JAZZ_STANDARD.form.templates
    assert JAZZ_STANDARD.feel == "swing" and JAZZ_STANDARD.texture == "jazz_swing"
    assert JAZZ_STANDARD.syncopation.push_offsets == (1.0, 0.5)
    m = MODAL_SOUL_JAZZ
    assert m.modes == frozenset({"dorian"}) and m.harmonic_rhythm.per_bar == (0, 2) and not m.open_line_required
    assert m.syncopation.push_offsets == (0.5,) and m.syncopation.sixteenth_density == (0.1, 0.4)
    assert m.feel == "straight" and m.texture == "soul_jazz_riff" and "vamp_16_aabb" in m.form.templates
    assert m.allowed_kinds == frozenset({"modal"}) and "bVI7-i" not in m.cadences
    assert not [e for e in m.chord_menu if e.kind in ("mediant", "tritone_sub")]
    for st, section in ((BLUES, "Blues"), (JAZZ_STANDARD, "Jazz standard"), (MODAL_SOUL_JAZZ, "Modal soul-jazz")):
        assert section in st.handbook


# ---- fix round 1 (slice-3 review: Important 1 and 2, controller rulings 3 and 4) --------------------------------
# Cases from the review's probes (probe_s3.py, probe_s3b.py).

def _blues_stanza(line1: str, cad1: str, line3: str, cad3: str) -> dict:
    """BLUES_AAB with other chords for lines 1 and 3. A slow change (bar 2 on I7) sings a skeleton of I7's tones in
    lines 1 and 2 (G, the 9th of IV7, in bar 2 instead of IV7's Eb); a plain ending (bar 12 on I7, no turnaround)
    reaches C on bar 12's downbeat."""
    a = copy.deepcopy(BLUES_AAB)
    a["harmony"]["lines"][0] = {"chords": line1, "cadence": cad1}
    a["harmony"]["lines"][2] = {"chords": line3, "cadence": cad3}
    if line1.split("|")[1].strip() == "C7":
        for i in (0, 1):
            a["skeleton"]["lines"][i]["notes"] = "G4 | G4 | E4 | C4"
            a["surface"]["lines"][i]["pitches"] = "G4 A4 G4 G4 E4 C4"
    if line3.split("|")[-1].strip() == "C7":
        a["skeleton"]["lines"][2]["notes"] = "G4 | F4 | E4 | C4"
        a["rhythm"]["lines"][2]["rhythm"] = "~2 2 2 2 | 4 _2 2 | 8 | _8"
        a["surface"]["lines"][2]["pitches"] = "G4 B4 A4 G4 F4 G4 E4 C4"
    return a


def test_blues_quick_change_with_turnaround_passes():
    assert all_stages(BLUES_AAB, "blues") == {}      # quick change in bar 2, V7 turnaround in bar 12


def test_blues_slow_change_without_turnaround_passes():
    """The standard 12-bar (review Important 1): line 1 held on I7 (a held-tonic line, like modal's i-held), the
    song ending IV7 I7 I7 with no turnaround (the plain blues ending: a PC may end the song)."""
    assert all_stages(_blues_stanza("C7 | C7 | C7 | C7", "I-held", "G7 | F7 | C7 | C7", "PC"), "blues") == {}


def test_blues_slow_change_with_turnaround_and_held_ending():
    assert all_stages(_blues_stanza("C7 | C7 | C7 | C7", "I-held", "G7 | F7 | C7 | G7 C7", "PAC"), "blues") == {}
    assert all_stages(_blues_stanza("C7 | F7 | C7 | C7", "PC", "G7 | F7 | C7 | C7", "I-held"), "blues") == {}


def test_blues_held_line_must_end_on_the_tonic():
    out = all_stages(_blues_stanza("C7 | C7 | C7 | F7", "I-held", "G7 | F7 | C7 | C7", "PC"), "blues")
    assert any(v.startswith("line 1: a I-held needs the line to end on I7") for v in out["harmony"]), out


def test_blues_song_may_not_end_open():
    out = all_stages(_blues_stanza("C7 | C7 | C7 | C7", "I-held", "G7 | F7 | C7 | G7", "HC"), "blues")
    assert "the last line must end with a PAC, I-held or PC: the song's full stop" in out["harmony"], out


def test_final_message_unchanged_for_a_single_final():
    a = copy.deepcopy(AABA_BRIDGE_DECLARED)
    a["harmony"]["lines"][3]["cadence"] = "HC"
    a["harmony"]["lines"][3]["chords"] = "Cmaj7 | A7 | Dm7 | G7 | Em7 | A7 | Dm7 | G7"
    out = all_stages(a, "jazz_standard")
    assert "the last line must end with a ii-V-I: the song's full stop" in out["harmony"], out


def test_modal_dominant_with_third_outside_the_mode_is_off_style():
    """C7 in F dorian: its E is not in the mode, so it is not a modal chord; the vamp's V7-i is named."""
    r = analyse(["Fm7", "C7", "Fm7"], parse_key("F dorian"), MODAL_SOUL_JAZZ).readings[1]
    assert (r.figure, r.kind) == ("V7", "chromatic")
    d = copy.deepcopy(DORIAN_VAMP_16)
    for i in (0, 1):
        d["harmony"]["lines"][i] = {"chords": "Fm7 | | C7 | Fm7", "cadence": "i-held"}
    out = all_stages(d, "modal_soul_jazz")
    assert "line 1: C7 (V7, chromatic) is not among the modal_soul_jazz style's chord kinds" in out["harmony"], out
    assert not any("should go to" in v for v in out["harmony"])


def test_modal_menu_dominants_keep_their_colour():
    key = parse_key("F dorian")
    for seq, fig, kind in ((["Fm7", "Bb7", "Fm7"], "IV7", "modal"), (["Fm7", "Eb", "Fm7"], "VII", "modal")):
        r = analyse(seq, key, MODAL_SOUL_JAZZ).readings[1]
        assert (r.figure, r.kind, r.function) == (fig, kind, "colour"), (seq, r)
    for sym in ("Db7", "Gb7", "D7"):   # the colour dominants left the style: not a modal kind
        assert analyse(["Fm7", sym, "Fm7"], key, MODAL_SOUL_JAZZ).readings[1].kind not in MODAL_SOUL_JAZZ.allowed_kinds


def test_modal_menu_may_list_the_off_mode_dominant():
    st = dataclasses.replace(MODAL_SOUL_JAZZ, name="modal_with_v7", chord_menu=MODAL_SOUL_JAZZ.chord_menu + (
        MenuEntry("V7", "modal", "colour", "the minor dominant as colour", "Modal soul-jazz"),))
    r = analyse(["Fm7", "C7", "Fm7"], parse_key("F dorian"), st).readings[1]
    assert (r.kind, r.function) == ("modal", "colour")


def test_modal_voice_leading_has_no_leading_tone_and_stable_sevenths():
    """Dorian has no leading tone (its seventh degree is Eb, not E), and the colour dominants' sevenths may hold."""
    assert not MODAL_SOUL_JAZZ.voice_leading.leading_tone_rises
    assert not MODAL_SOUL_JAZZ.voice_leading.sevenths_fall
    key = parse_key("F dorian")
    for seq in (["Bb7", "Fm7"], ["Db7", "Fm7"], ["Eb", "Fm7"], ["Fm7", "Fm7"]):
        assert analyse(seq, key, MODAL_SOUL_JAZZ).tendencies(0) == [], seq
    cp_vl = dataclasses.replace(MODAL_SOUL_JAZZ, name="modal_cp_vl", voice_leading=COMMON_PRACTICE.voice_leading)
    t = analyse(["Bb7", "Fm7"], key, cp_vl).tendencies(0)
    assert {(x.pc, x.direction) for x in t} == {(4, +1), (8, -1)}   # E rises, Bb7's Ab falls
    t = analyse(["C7", "Fm"], parse_key("Fm"), COMMON_PRACTICE).tendencies(0)
    assert {(x.pc, x.direction) for x in t} >= {(4, +1), (10, -1)}  # common practice: E rises, C7's Bb falls



def test_check_profile_fails_a_meter_the_texture_cannot_render():
    """A pattern texture renders only its SUPPORTED_METERS; a style that offers more fails check_profile."""
    import dataclasses
    from scripts.music_spec.styles import check_profile
    assert not [p for p in check_profile(BLUES) if "cannot render" in p]
    bad = dataclasses.replace(BLUES, meters=frozenset({"4/4", "12/8"}))
    assert any("cannot render meters ['12/8']" in p for p in check_profile(bad))
