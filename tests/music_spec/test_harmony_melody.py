"""harmony's melody rules: note roles, chord scales, tendencies, non-chord tones, outer voices (composer-fundamentals
design, *Melody rules and the fair in-key share*; plan Task 9).

Run: /home/newub/w/vamp-interface/.venv-music/bin/python -I -m pytest tests/music_spec/test_harmony_melody.py -q
"""
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from scripts.music_spec.harmony import (Tendency, analyse, chord_scale, nonchord_type, note_role,  # noqa: E402
                                        outer_voice_motion, parse_key)
from scripts.music_spec.styles import COMMON_PRACTICE as CP  # noqa: E402
from scripts.music_spec.styles import ELECTRO_SWING as ES  # noqa: E402

C = parse_key("C")


def read1(sym, key, style=CP):
    return analyse([sym], parse_key(key), style).readings[0]


def read_in(syms, key, i, style=CP):
    return analyse(syms, parse_key(key), style).readings[i]


def test_note_role():
    g7 = read1("G7", "C")
    assert note_role(65, g7, C, CP) == "chord_tone" and note_role(69, g7, C, CP) == "scale"
    assert note_role(61, g7, C, CP) == "outside"
    assert note_role(63, read1("C7", "C", ES), C, ES) == "blue"      # C7 reads T through ES's I7 menu entry (Task 8, F10)


def test_note_role_extension_and_blue_needs_t_or_d():
    assert note_role(62, read1("C", "C", ES), C, ES) == "extension"   # the 9th of a major chord in electro
    assert note_role(63, read1("F", "C", ES), C, ES) == "outside"     # a blue note over a predominant is not colour


def test_chord_scales():
    avail, avoid = chord_scale(read1("Dm7", "C"), C, CP)
    assert {11} <= avail and 11 not in avoid                     # B is Dorian's 6th
    avail, _ = chord_scale(read_in(["A7", "Dm"], "C", 0), C, CP)
    assert 5 in avail                                            # V7/ii: Mixolydian b13 (F)


def test_chord_scales_named():
    assert chord_scale(read1("G7", "C"), C, CP)[0] == frozenset({7, 9, 11, 0, 2, 4, 5})              # Mixolydian
    assert chord_scale(read_in(["B7", "Em"], "C", 0), C, CP)[0] == frozenset({11, 0, 3, 4, 6, 7, 9})  # Phryg. dom.
    assert chord_scale(read_in(["Db7", "C"], "C", 0), C, CP)[0] == frozenset({1, 3, 5, 7, 8, 10, 11})  # Lydian dom.
    assert chord_scale(read1("Cmaj7", "C"), C, CP) == (frozenset({0, 2, 4, 5, 7, 9, 11}), frozenset({5}))  # Ionian


def test_tendencies():
    t = analyse(["D7", "G"], C, CP).tendencies(0)
    assert Tendency(6, +1, "the third of V7/V rises to G") in t                # F# up
    assert any(x.pc == 0 and x.direction == -1 for x in t)                      # the 7th (C) falls
    assert any(x.pc == 5 and x.direction == -1 for x in analyse(["G13", "C"], C, CP).tendencies(0))   # L6
    ger = analyse(["C", "Ab7", "G"], C, CP).tendencies(1)        # the aug6 context (F3): T before, V after
    assert not any("seventh" in x.reason for x in ger) and {(8, -1), (6, +1)} <= {(x.pc, x.direction) for x in ger}


def test_tendencies_leading_tone_mixture_neapolitan():
    assert Tendency(11, +1, "the leading tone rises to the tonic") in analyse(["G7", "C"], C, CP).tendencies(0)
    assert not any(x.pc == 11 for x in analyse(["G7", "C"], C, ES).tendencies(0))   # electro: it may stay
    assert Tendency(8, -1, "b6 falls to 5") in analyse(["C", "Fm", "C"], C, CP).tendencies(1)
    assert Tendency(1, -1, "b2 falls to the leading tone") in analyse(["Cm", "Db/F", "G7"], parse_key("Cm"),
                                                                      CP).tendencies(1)
    assert not any("seventh" in x.reason for x in analyse(["C7"], C, ES).tendencies(0))  # a T-reading I7 is stable


def test_tritone_sub_seventh_may_fall():          # F3: the same symbols without a previous chord are subV7/V
    sub = {(x.pc, x.direction) for x in analyse(["Ab7", "G"], C, CP).tendencies(0)}
    assert (6, +1) not in sub and (6, -1) in sub   # Gb is a falling seventh here, never a rising augmented sixth


@pytest.mark.parametrize("prev,p,nxt,held,want", [(60, 62, 64, False, "passing"), (60, 62, 60, False, "neighbour"),
    (55, 62, 60, False, "appoggiatura"), (60, 62, 57, False, "escape"), (62, 62, 60, True, "suspension"),
    (60, 62, 62, False, "anticipation"), (55, 62, 67, False, "unprepared")])
def test_nonchord_type(prev, p, nxt, held, want):
    assert nonchord_type(prev, p, nxt, held) == want


def test_nonchord_type_at_the_edges():
    assert nonchord_type(None, 62, 60, False) == "appoggiatura" and nonchord_type(60, 62, None, False) == "escape"
    assert nonchord_type(None, 62, None, False) == "unprepared"


def test_outer_voice_motion():
    assert [m.kind for m in outer_voice_motion([67, 69], [60, 62])] == ["parallel5"]
    assert [m.kind for m in outer_voice_motion([72, 74], [60, 62])] == ["parallel8"]
    assert outer_voice_motion([64, 65], [60, 62]) == []
