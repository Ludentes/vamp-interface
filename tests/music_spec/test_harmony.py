"""harmony: declared keys and chord readings on music21 (composer-fundamentals design, *Harmony slice*).

Run: /home/newub/w/vamp-interface/.venv-music/bin/python -I -m pytest tests/music_spec/test_harmony.py -q
"""
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.music_spec import staged  # noqa: E402
from scripts.music_spec.harmony import KeySpec, parse_key  # noqa: E402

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
