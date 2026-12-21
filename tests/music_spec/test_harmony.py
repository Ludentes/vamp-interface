"""harmony: declared keys and chord readings on music21 (composer-fundamentals design, *Harmony slice*).

Run: /home/newub/w/vamp-interface/.venv-music/bin/python -I -m pytest tests/music_spec/test_harmony.py -q
"""
import dataclasses
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.music_spec import score_spec, staged  # noqa: E402
from scripts.music_spec.harmony import KeySpec, analyse, parse_key, unconfirmed_message  # noqa: E402
from scripts.music_spec.styles import COMMON_PRACTICE as CP  # noqa: E402
from scripts.music_spec.styles import ELECTRO_SWING as ES  # noqa: E402
from scripts.music_spec.styles import MenuEntry  # noqa: E402

MAJORS = ("C", "G", "D", "A", "E", "B", "F#", "C#", "F", "Bb", "Eb", "Ab", "Db", "Gb", "Cb")
MINORS = ("Am", "Em", "Bm", "F#m", "C#m", "G#m", "D#m", "A#m", "Dm", "Gm", "Cm", "Fm", "Bbm", "Ebm", "Abm")
ALL_30_KEYS = MAJORS + MINORS   # the 15 spelled major keys and their 15 relative minors


# ---- KeySpec and parse_key (Task 3) ---------------------------------------------------------------------------

def test_parse_key_forms():
    assert parse_key("Eb") == KeySpec("Eb", "major") and parse_key("Cm") == KeySpec("C", "minor")
    assert parse_key("F dorian") == KeySpec("F", "dorian") and parse_key("D Mixolydian").mode == "mixolydian"
    with pytest.raises(ValueError, match="F dorian"):   # the message lists the forms
        parse_key("H blues")


def test_name_roundtrips():
    assert [str(parse_key(k)) for k in ("Eb", "Cm", "Bbm", "F dorian", "D Mixolydian", "A harmonic_minor")] \
        == ["Eb", "Cm", "Bbm", "F dorian", "D mixolydian", "A harmonic_minor"]
    assert all(parse_key(parse_key(k).name) == parse_key(k) for k in ALL_30_KEYS)


def test_pcs():
    assert parse_key("F dorian").pcs == {5, 7, 8, 10, 0, 2, 3}
    assert parse_key("Cm").pcs == {0, 2, 3, 5, 7, 8, 10, 11}      # = old spec.MINOR: raised leading tone kept
    assert parse_key("C").pcs == {0, 2, 4, 5, 7, 9, 11}


def test_degree_and_spell():
    assert parse_key("Cm").degree(63) == (3, 0) and parse_key("C").degree(63) == (3, -1)
    assert parse_key("Cm").spell(63) == "Eb4" and parse_key("E").spell(63) == "D#4"
    assert parse_key("F dorian").degree("Ab4") == (3, 0)


@pytest.mark.parametrize("key", ALL_30_KEYS)
def test_spell_roundtrips_through_staged_midi(key):
    k = parse_key(key)
    assert all(staged.midi(k.spell(m)) == m for m in range(48, 85))


def test_abc_key_keeps_the_signature():
    assert [parse_key(k).abc_key() for k in ("F dorian", "D mixolydian", "Eb", "Ebm", "E phrygian", "A harmonic_minor")] \
        == ["Cm", "G", "Eb", "Ebm", "Am", "Am"]


def test_transposed_keys():
    assert parse_key("F dorian").transposed(2) == KeySpec("G", "dorian")
    assert parse_key("B").transposed(1).tonic == "C" and parse_key("Eb").transposed(-1).tonic == "D"
    assert "##" not in parse_key("F#m").transposed(1).spell(66)
    assert parse_key("Cb").spell(59) == "Cb4" and parse_key("Gb").transposed(0) == KeySpec("Gb", "major")


# ---- analyse core: readings, figures, functions, modal kinds, menu first (Task 5) --------------------------

@pytest.mark.parametrize("sym,fig,fn", [("C", "I", "T"), ("Dm", "ii", "S"), ("F", "IV", "S"), ("G7", "V7", "D"),
                                        ("Am", "vi", "T"), ("Bdim", "vii°", "D")])
def test_diatonic_major(sym, fig, fn):
    r = analyse([sym], parse_key("C"), CP).readings[0]
    assert (r.figure, r.function, r.kind) == (fig, fn, "diatonic")


def test_diatonic_minor():
    rs = analyse(["Cm", "Fm", "G7", "Ab"], parse_key("Cm"), CP).readings
    assert [r.figure for r in rs] == ["i", "iv", "V7", "VI"] and [r.function for r in rs] == ["T", "S", "D", "T"]


def test_function_exceptions_are_the_three_named():   # F1: music21 first; these three are the only overrides
    assert analyse(["Em"], parse_key("C"), CP).readings[0].function == "colour"                  # iii (music21: Dp)
    assert [r.function for r in analyse(["Eb", "Bb"], parse_key("Cm"), CP).readings] == ["colour", "colour"]  # III, VII
    assert analyse(["Bdim7", "Cm"], parse_key("Cm"), CP).readings[0].function == "D"              # vii°7 (music21: None)
    assert analyse(["Ddim"], parse_key("Cm"), CP).readings[0].function == "S"                     # ii° from music21 (Sp)


def test_dorian_modal_readings():
    rs = analyse(["Fm7", "Bb7", "Dm7"], parse_key("F dorian"), CP).readings
    assert [(r.figure, r.kind) for r in rs] == [("i7", "modal"), ("IV7", "modal"), ("vi7", "modal")]
    assert [r.function for r in rs] == ["T", "colour", "colour"]


def test_figure_has_no_figured_bass_noise():
    assert analyse(["Ab7"], parse_key("C"), CP).readings[0].figure == "bVI7"   # music21 says bVI7#5#3 (d4)


def test_menu_entry_decides_reading():
    st = dataclasses.replace(CP, name="t_menu", chord_menu=(MenuEntry("I7", "diatonic", "T", "blues tonic", "Blues"),))
    r = analyse(["C7", "F7"], parse_key("C"), st).readings[0]
    assert (r.function, r.kind, r.target) == ("T", "diatonic", None)


def test_unreadable_symbol_names_it():
    with pytest.raises(ValueError, match="Cxyz"):
        analyse(["C", "Cxyz"], parse_key("C"), CP)


def test_cache_key_includes_style():
    st = dataclasses.replace(CP, name="t_menu2", chord_menu=(MenuEntry("I7", "diatonic", "T", "", ""),))
    assert analyse(["C7", "F"], parse_key("C"), st).readings[0].function != \
        analyse(["C7", "F"], parse_key("C"), CP).readings[0].function


def test_reading_fields():
    r = analyse(["G7/B"], parse_key("C"), CP).readings[0]
    assert (r.symbol, r.root, r.bass, r.quality, r.degree, r.alteration, r.inversion, r.seventh) == \
        ("G7/B", "G", "B", "dom", 5, 0, 1, True)
    assert r.figure == "V65" and r.pcs == frozenset({7, 11, 2, 5})


# ---- applied chords, tritone substitutes, backdoor (Task 6) ---------------------------------------------------

def test_secondary_dominant_confirmed():
    r = analyse(["D7", "G"], parse_key("C"), CP).readings[0]
    assert (r.kind, r.figure, r.target, r.confirmed, r.function) == ("applied", "V7/V", "V", True, "D")
    assert analyse(["F#dim7", "G"], parse_key("C"), CP).readings[0].figure == "vii°7/V"


def test_secondary_dominant_unconfirmed():
    r = analyse(["D7", "C"], parse_key("C"), CP).readings[0]
    assert r.kind == "chromatic" and r.figure == "II7" and r.confirmed is None
    assert unconfirmed_message(analyse(["D7"], parse_key("C"), CP, next_symbol="C").readings[0], parse_key("C")) \
        == "D7 is V7/V: it should go to G (or to another applied chord)"


def test_d4_traps():
    assert analyse(["Eb", "Cm"], parse_key("Cm"), CP).readings[0].kind != "applied"
    assert analyse(["Bb", "Eb"], parse_key("Bb"), CP).readings[0].kind == "diatonic"   # diatonic triad, not V/IV


def test_chain_and_deceptive():
    rs = analyse(["E7", "A7", "D7", "G7", "C"], parse_key("C"), CP).readings
    assert all(r.confirmed for r in rs[:3]) and [r.figure for r in rs[:3]] == ["V7/vi", "V7/ii", "V7/V"]
    r = analyse(["E7", "F"], parse_key("C"), CP).readings[0]                         # deceptive: F a semitone above E
    assert (r.kind, r.figure, r.confirmed) == ("applied", "V7/vi", True)
    no_dc = dataclasses.replace(CP, name="t_no_deceptive", deceptive=False) if hasattr(CP, "deceptive") else None
    if no_dc:                                                                       # runs once Task 28 adds the field
        assert analyse(["E7", "F"], parse_key("C"), no_dc).readings[0].confirmed is None
    assert analyse(["E7", "C"], parse_key("C"), CP).readings[0].confirmed is None   # C is a third below: not deceptive


def test_deceptive_needs_a_non_tonic_target():   # F8: G7 Am in C stays a diatonic V7 (the DC pattern reads it)
    assert analyse(["G7", "Am"], parse_key("C"), CP).readings[0].kind == "diatonic"
    assert analyse(["E7", "F#m"], parse_key("C"), CP).readings[0].confirmed is True
    assert analyse(["E7", "F"], parse_key("C"), CP).readings[0].target == "vi"


def test_tritone_sub_and_backdoor():
    assert analyse(["Db7", "C"], parse_key("C"), CP).readings[0].figure == "subV7"
    assert analyse(["Ab7", "G"], parse_key("C"), CP).readings[0].figure == "subV7/V"   # no previous chord: not aug6 (F3)
    r = analyse(["Bb7", "C"], parse_key("C"), CP).readings[0]
    assert (r.kind, r.function) == ("backdoor", "D")


def test_applied_confirmed_across_line_break():
    assert analyse(["C", "D7"], parse_key("C"), CP, next_symbol="G").readings[-1].confirmed is True


def test_applied_at_song_end():
    r = analyse(["C", "D7"], parse_key("C"), CP, next_symbol=None).readings[-1]
    assert r.kind == "chromatic" and "should go to G" in unconfirmed_message(r, parse_key("C"))


def test_unconfirmed_message_for_dim7():
    r = analyse(["F#dim7", "C"], parse_key("C"), CP).readings[0]
    assert unconfirmed_message(r, parse_key("C")) == "F#dim7 is vii°7/V: it should go to G (or to another applied chord)"


# ---- mixture, Neapolitan, augmented sixths, mediants, dim embellishments, Picardy, inversions (Task 7) ------

@pytest.mark.parametrize("syms,key,i,kind,fig,fn", [
    (["C", "Fm", "C"], "C", 1, "mixture", "iv", "S"),
    (["C", "Ab", "G7"], "C", 1, "mixture", "bVI", "T"),       # replaces vi
    (["Cm", "Db/F", "G7"], "Cm", 1, "neapolitan", "bII6", "S"),
    (["C", "Ab7", "G"], "C", 1, "aug6", "Ger6", "S"),          # T before, V after: respelled Gb -> F#, then music21 says German
    (["C", "E", "C"], "C", 1, "mediant", "III", "colour"),     # a third from the previous root, major where iii is minor;
                                                               # not borrowed (C minor has Eb), not applied (III of C, not V of C)
    (["C", "C#dim7", "Dm"], "C", 1, "passing_dim", "#i°7", "passing"),
    (["C", "Cdim7", "C"], "C", 1, "common_tone", "ct°7", "embellishing"),
    (["Cm", "G7", "C"], "Cm", 2, "picardy", "I", "T"),
])
def test_chromatic_kinds(syms, key, i, kind, fig, fn):
    r = analyse(syms, parse_key(key), CP).readings[i]
    assert (r.kind, r.figure, r.function) == (kind, fig, fn)


def test_order_passing_dim_vs_applied_and_mixture_vs_mediant():   # F2
    assert analyse(["F#dim7", "G"], parse_key("C"), CP).readings[0].kind == "applied"          # no previous chord
    assert analyse(["C", "F#dim7", "G"], parse_key("C"), CP).readings[1].kind == "applied"     # C -> F# is not a semitone
    assert analyse(["C", "Ab", "C"], parse_key("C"), CP).readings[1].kind == "mixture"         # borrowed beats mediant
    assert analyse(["Ab7"], parse_key("C"), CP).readings[0].kind != "aug6"                     # no context: no aug6


def test_french_sixth_and_picardy_only_at_the_song_end():
    assert analyse(["F", "Ab7b5", "G"], parse_key("C"), CP).readings[1].figure == "Fr6"
    assert analyse(["Cm", "G7", "C"], parse_key("Cm"), CP, next_symbol="Fm").readings[2].kind != "picardy"


def test_inversions():
    rs = analyse(["C/E", "G/D", "C"], parse_key("C"), CP).readings
    assert [r.inversion for r in rs] == [1, 2, 0]


def test_six_four_must_be_cadential():
    assert analyse(["C/G", "G7", "C"], parse_key("C"), CP).six_four_violations() == []
    assert analyse(["C", "F/C", "C"], parse_key("C"), CP).six_four_violations() == []    # pedal
    assert analyse(["C", "F/C", "Dm"], parse_key("C"), CP).six_four_violations() == [1]


def test_six_four_passing_and_across_line_end():
    assert analyse(["C", "G/D", "C/E"], parse_key("C"), CP).six_four_violations() == []     # bass C D E: passing
    assert analyse(["F", "C/G"], parse_key("C"), CP, next_symbol="G7").six_four_violations() == []


def test_slash_chord_non_chord_bass():
    r = analyse(["C/D", "F/G", "C"], parse_key("C"), CP).readings[0]
    assert (r.root, r.bass, r.inversion) == ("C", "D", 0)


def test_enharmonic_respelling_same_figures():   # audit: D#-minor draft vs its Eb-minor respelling
    a = analyse(["D#m", "G#m", "A#7", "D#m"], parse_key("D#m"), CP).readings
    b = analyse(["Ebm", "Abm", "Bb7", "Ebm"], parse_key("Ebm"), CP).readings
    assert [r.figure for r in a] == [r.figure for r in b]


# ---- cadences on harmonic arrival (Task 8) --------------------------------------------------------------------

def test_held_tonic_reads_as_pac():
    p = analyse(["G7", "C", "C"], parse_key("C"), CP)
    assert p.cadence_at(2, CP) == "PAC" and [r.symbol for r in p.arrival(2) if r] == ["G7", "C"]


def test_picardy_is_a_tonic_arrival():
    assert analyse(["G7", "C"], parse_key("Cm"), CP).cadence_at(1, CP) == "PAC"


def test_electro_minor_key_ends_on_major_tonic():
    assert analyse(["D7", "Gm6"], parse_key("Gm"), ES).cadence_at(1, ES) == "PAC"
    assert analyse(["G7", "Cm"], parse_key("C"), ES).cadence_at(1, ES) != "PAC"   # no minor tonic in major


def picardy_spec(tmp_path):
    """A common-practice draft in C minor whose last chord is C major (audit p1 "scores": it scored 0.0)."""
    sys.path.insert(0, str(Path(__file__).parent))
    from test_electro_review import spec_from_lead
    return spec_from_lead(tmp_path, "chords: Cm | G7 | C\nthe:Eb4:2 light:D4:2 is:B3:4 low:C4:16", key="Cm")


def test_picardy_cadence_score(tmp_path):     # audit p1 "scores": a Picardy draft scored 0.0 before
    assert score_spec.harmony_scores(picardy_spec(tmp_path))["cadence"] >= 0.7


def test_declared_iac_checked_with_matches():   # F4: validate_harmony tests the declared name, not cadence_at
    p = analyse(["G7", "C"], parse_key("C"), CP)
    assert CP.cadences["IAC"].matches(*p.arrival(1), parse_key("C")) and p.cadence_at(1, CP) == "PAC"


def test_electro_tonic_seventh_reads_t():     # F10
    assert analyse(["C7"], parse_key("C"), ES).readings[0].function == "T"


def test_cp_pac_approach_is_v_not_a_substitute():   # today's CP roles: only the chord on degree 5 is dominant
    assert analyse(["Db7", "C"], parse_key("C"), CP).cadence_at(1, CP) is None
    assert analyse(["Db7", "C"], parse_key("C"), ES).cadence_at(1, ES) == "PAC"


# ---- slice-1 review, fix round 1 -------------------------------------------------------------------------------

def _r(symbols, key="C", style=CP, nxt=None):
    return analyse(symbols, parse_key(key), style, nxt)


def test_major_seventh_figure_is_not_the_dominant_seventh():   # Important 1
    assert [r.figure for r in _r(["Cmaj7", "C7", "Fmaj7", "F7"]).readings[:1]] == ["Imaj7"]
    figs = [r.figure for r in _r(["Cmaj7", "Fmaj7", "Cmaj7/E", "C"]).readings]
    assert figs[0] == "Imaj7" and figs[1] == "IVmaj7" and figs[2] == "Imaj65"
    assert _r(["C7", "F"]).readings[0].figure != _r(["Cmaj7", "F"]).readings[0].figure


@pytest.mark.parametrize("sym", ["Dbmaj7", "Bbmaj7"])
def test_electro_major_sevenths_are_not_menu_dominants(sym):   # Important 1: bII7 / bVII7 menu entries
    r = _r(["C", sym, "C"], style=ES).readings[1]
    assert r.kind not in ("tritone_sub", "backdoor") and r.function != "D", r


@pytest.mark.parametrize("key,prog,kinds", [("C", ["C", "Ab", "Bb", "C"], ["mixture", "mixture"]),
                                            ("F", ["F", "Db", "Eb", "F"], ["mixture", "mixture"]),
                                            ("F", ["F", "Ab", "Bb", "F"], ["mixture", "diatonic"]),
                                            ("C", ["C", "Eb", "F", "C"], ["mixture", "diatonic"])])
def test_borrowed_major_triads_are_mixture_in_every_key(key, prog, kinds):   # Important 2
    rs = _r(prog, key).readings
    assert [r.kind for r in rs[1:3]] == kinds, rs


@pytest.mark.parametrize("prog,i,target", [(["C", "D7", "D7", "G"], 1, "V"),               # a restatement
                                           (["C", "D7", "C/G", "G7", "C"], 1, "V"),        # through the cadential 6-4
                                           (["E", "A#dim7", "E/B", "B7", "E"], 1, "V")])   # vii°7/V through I6/4
def test_applied_confirmation_looks_past_repeats_and_the_cadential_six_four(prog, i, target):   # Important 3
    key = "E" if prog[0] == "E" else "C"
    p = _r(prog, key)
    assert (p.readings[i].kind, p.readings[i].target) == ("applied", target), p.readings[i]
    assert p.unconfirmed() == []


@pytest.mark.parametrize("prog", [["F", "D7", "C"], ["C", "E7", "C"], ["C", "D7", "C"]])
def test_unconfirmed_dominants_are_not_absorbed_as_mediants(prog):   # Important 3
    p = _r(prog)
    assert p.unconfirmed() == [1], p.readings


def test_ii_predominant_quality_is_an_electro_rule():   # Important 4
    assert _r(["Dm6", "C"], style=ES).readings[0].function != "S"
    assert _r(["Dm6", "C"]).readings[0].function == "S"
    for sym in ("Dm7", "Dm7b5", "Dm"):
        assert _r([sym, "C"], style=ES).readings[0].function == "S"


def test_music21_function_errors_are_value_errors(monkeypatch):   # Spec T3: no music21 error swallowed
    from scripts.music_spec import harmony as H
    m = H._m21()

    def boom(*a, **k):
        raise RuntimeError("probe")
    monkeypatch.setattr(m.analysis.harmonicFunction, "romanToFunction", boom)
    H._diatonic_function.cache_clear()
    try:
        with pytest.raises(ValueError, match="cannot read the function of ii in C"):
            H._diatonic_function("ii", 2, "m", parse_key("C"))
    finally:
        H._diatonic_function.cache_clear()
