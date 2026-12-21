"""Theory as algebra: harmony's keys, modes and chromatic devices as properties on the line of fifths, over all 15
spelled major keys and their 15 relative minors (composer-fundamentals plan Task 15; handbook *Theory as algebra*).
A failure is a finding in harmony, never a property to weaken.

Run: /home/newub/w/vamp-interface/.venv-music/bin/python -I -m pytest tests/music_spec/test_theory_properties.py -q
"""
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from music21 import interval, pitch  # noqa: E402

from scripts.music_spec.harmony import KeySpec, analyse, m21_chord, parse_key  # noqa: E402
from scripts.music_spec.spec import parse_chord  # noqa: E402
from scripts.music_spec.styles import COMMON_PRACTICE as CP  # noqa: E402

MAJORS = ("Cb", "Gb", "Db", "Ab", "Eb", "Bb", "F", "C", "G", "D", "A", "E", "B", "F#", "C#")
MINORS = ("Abm", "Ebm", "Bbm", "Fm", "Cm", "Gm", "Dm", "Am", "Em", "Bm", "F#m", "C#m", "G#m", "D#m", "A#m")
KEYS = MAJORS + MINORS
LETTER_FIFTHS = {"F": -1, "C": 0, "G": 1, "D": 2, "A": 3, "E": 4, "B": 5}
WINDOWS = {"lydian": 0, "major": -1, "mixolydian": -2, "dorian": -3, "aeolian": -4, "phrygian": -5, "locrian": -6}


def fifths(name: str) -> int:
    """A note name's place on the line of fifths (C = 0, G = 1, F = -1, F# = 6, Bb = -2), from music21's letter
    and alter."""
    p = pitch.Pitch(re.sub(r"-?\d+$", "", name).replace("b", "-") if len(name) > 1 else name)
    return LETTER_FIFTHS[p.step] + 7 * int(p.alter)


def name_at(f: int) -> str | None:
    """The note name at a place on the line of fifths; None where it needs a double accidental."""
    acc = (f + 1) // 7
    if abs(acc) > 1:
        return None
    return "FCGDAEB"[(f + 1) % 7] + {-1: "b", 0: "", 1: "#"}[acc]


def tonic_f(key: str) -> int:
    return fifths(parse_key(key).tonic)


def minor(key: str) -> bool:
    return parse_key(key).is_minor_third


def tonic_symbol(key: str) -> str:
    return parse_key(key).tonic + ("m" if minor(key) else "")


@pytest.mark.parametrize("tonic", MAJORS)
@pytest.mark.parametrize("mode", list(WINDOWS))
def test_modes_are_windows_on_the_line_of_fifths(tonic, mode):
    """Each mode's collection is seven adjacent fifths, the Ionian window [-1, 5] translated: Lydian [0, 6] ...
    Locrian [-6, 0] around the tonic."""
    t, a = fifths(tonic), WINDOWS[mode]
    if abs(t + a + 1) > 7:
        pytest.skip("more than seven accidentals")
    k = KeySpec(tonic, mode)
    assert sorted(fifths(n) for n in k.names.values()) == list(range(t + a, t + a + 7))


@pytest.mark.parametrize("key", KEYS)
def test_augmented_sixth_is_a_dominant_seventh_mod_12_spelled_apart(key):
    """The German sixth on b6 sounds as the dominant seventh on b6 (the same pitch classes) and is spelled apart:
    its sixth is +10 fifths from the bass (A6), the dominant seventh's -2 (m7). Read before V after a tonic."""
    t = tonic_f(key)
    b6, five = name_at(t - 4), name_at(t + 1)
    if None in (b6, five):
        pytest.skip("double accidental")
    sym = b6 + "7"
    r = analyse([tonic_symbol(key), sym, five + "7"], parse_key(key), CP).readings[1]
    assert r.kind == "aug6" and r.figure == "Ger6"
    assert r.pcs == parse_chord(0.0, sym).pcs
    seventh = [p for p in m21_chord(parse_chord(0.0, sym)).pitches if (p.pitchClass - fifths(b6) * 7) % 12 == 10][0]
    assert fifths(seventh.name.replace("-", "b")) - fifths(b6) == -2
    a6 = interval.Interval("A6").transposePitch(pitch.Pitch(b6.replace("b", "-")))
    assert fifths(a6.name.replace("-", "b")) - fifths(b6) == 10 and a6.pitchClass == seventh.pitchClass


TARGETS_MAJOR = {"ii": (2, "m"), "iii": (4, "m"), "IV": (-1, ""), "V": (1, ""), "vi": (3, "m")}
TARGETS_MINOR = {"III": (-3, ""), "iv": (-1, "m"), "V": (1, ""), "VI": (-4, ""), "VII": (-2, "")}


@pytest.mark.parametrize("key", KEYS)
def test_applied_dominant_is_a_fifth_above_its_target(key):
    """V/x: the root one fifth above x's root, read V in x's key, and read applied with target x."""
    t = tonic_f(key)
    for x, (off, q) in (TARGETS_MINOR if minor(key) else TARGETS_MAJOR).items():
        root, target = name_at(t + off + 1), name_at(t + off)
        if None in (root, target):
            continue
        r = analyse([tonic_symbol(key), root + "7", target + q], parse_key(key), CP).readings[1]
        assert (r.kind, r.target) == ("applied", x), (key, x, r)
        assert KeySpec(target, "minor" if q else "major").degree(root) == (5, 0)


@pytest.mark.parametrize("key", KEYS)
def test_tritone_sub_swaps_third_and_seventh(key):
    """subV7's third and seventh are V7's seventh and third (mod 12); its root is V's minus six fifths."""
    t = tonic_f(key)
    v, sub = name_at(t + 1), name_at(t + 1 - 6)
    if None in (v, sub):
        pytest.skip("double accidental")
    vr, sr = fifths(v) * 7 % 12, fifths(sub) * 7 % 12
    assert {(sr + 4) % 12, (sr + 10) % 12} == {(vr + 10) % 12, (vr + 4) % 12}
    r = analyse([tonic_symbol(key), sub + "7", tonic_symbol(key)], parse_key(key), CP).readings[1]
    assert (r.kind, r.function) == ("tritone_sub", "D")


@pytest.mark.parametrize("key", KEYS)
def test_neapolitan_root_five_fifths_below_the_tonic_third_in_the_bass(key):
    t = tonic_f(key)
    root, third, five = name_at(t - 5), name_at(t - 5 + 4), name_at(t + 1)
    if None in (root, third, five):
        pytest.skip("double accidental")
    r = analyse([tonic_symbol(key), f"{root}/{third}", five + "7"], parse_key(key), CP).readings[1]
    assert (r.kind, r.function, r.inversion) == ("neapolitan", "S", 1)


@pytest.mark.parametrize("key", MINORS)
def test_picardy_third_is_four_fifths_up_where_the_minor_window_holds_minus_three(key):
    t = tonic_f(key)
    k = parse_key(key)
    assert t - 3 in {fifths(n) for n in k.names.values()} and t + 4 not in {fifths(n) for n in k.names.values()}
    five = name_at(t + 1)
    r = analyse([tonic_symbol(key), five + "7", k.tonic], k, CP).readings[-1]
    assert (r.kind, r.function) == ("picardy", "T")


# A progression in C (and one in C minor) using every device; transposed by moving every root and bass along the
# line of fifths, so each target key spells it with letters (enharmonic keys such as Gb and F# both appear).
PROG_MAJOR = ["C", "A7", "Dm", "G7", "C", "Fm", "C", "Ab7", "G7", "C", "Db/F", "G7", "C", "Db7", "C", "Bb7", "C"]
PROG_MINOR = ["Cm", "D7", "G", "Cm", "Ab7", "G7", "Cm", "Db/F", "G7", "C"]


def transpose(prog: list[str], d: int) -> list[str] | None:
    out = []
    for sym in prog:
        m = re.fullmatch(r"([A-G][#b]?)(.*?)(?:/([A-G][#b]?))?", sym)
        root = name_at(fifths(m.group(1)) + d)
        bass = name_at(fifths(m.group(3)) + d) if m.group(3) else ""
        if root is None or bass is None:
            return None
        out.append(root + m.group(2) + ("/" + bass if m.group(3) else ""))
    return out


def shape(prog, key):
    return [(r.figure, r.kind, r.target) for r in analyse(prog, parse_key(key), CP).readings]


# More progressions (slice-1 review, Important 2 and 3): borrowed bVI/bVII and bII/bIII triads, applied chords
# through restatements and a cadential six-four, an unconfirmed dominant, a vii°7/V.
PROGS_MAJOR = [PROG_MAJOR, ["C", "Ab", "Bb", "C"], ["C", "Db", "Eb", "C"], ["C", "D7", "D7", "G"],
               ["C", "D7", "C/G", "G7", "C"], ["C", "E7", "C"], ["C", "F#dim7", "C/G", "G7", "C"],
               ["C", "Cmaj7", "Fmaj7", "Dm7", "G7", "C"]]
PROGS_MINOR = [PROG_MINOR, ["Cm", "Ab", "Bb", "Cm"], ["Cm", "D7", "Cm/G", "G7", "Cm"]]


@pytest.mark.parametrize("n", range(max(len(PROGS_MAJOR), len(PROGS_MINOR))))
@pytest.mark.parametrize("key", KEYS)
def test_analyse_is_invariant_under_transposition_and_respelling(key, n):
    progs = PROGS_MINOR if minor(key) else PROGS_MAJOR
    if n >= len(progs):
        pytest.skip("no such progression in this mode")
    home, prog = ("Cm", progs[n]) if minor(key) else ("C", progs[n])
    moved = transpose(prog, tonic_f(key) - tonic_f(home))
    if moved is None:
        pytest.skip("double accidental")
    assert shape(moved, key) == shape(prog, home)
    assert analyse(moved, parse_key(key), CP).unconfirmed() == analyse(prog, parse_key(home), CP).unconfirmed()
