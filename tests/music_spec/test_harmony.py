"""harmony: declared keys and chord readings on music21 (composer-fundamentals design, *Harmony slice*).

Run: /home/newub/w/vamp-interface/.venv-music/bin/python -I -m pytest tests/music_spec/test_harmony.py -q
"""
import dataclasses
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.music_spec import staged  # noqa: E402
from scripts.music_spec.harmony import KeySpec, analyse, parse_key  # noqa: E402
from scripts.music_spec.styles import COMMON_PRACTICE as CP  # noqa: E402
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
