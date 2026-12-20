"""PROBE (FAILS = bug): pitch._transposition histogram bins have integer edges, so a vocal 2 cents flat of an
integer-MIDI score is read as a -1 semitone transposition and pitch_acc_50c_transp collapses to 0."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).parent))
from _helpers import NOTES, f0_from_notes
from scripts.music_eval import pitch as P


def test_two_cents_flat_is_not_a_transposition():
    r = P.melody(f0_from_notes(NOTES, 20, -0.02), NOTES)
    assert r["transpose_st"] == 0
    assert r["pitch_acc_50c_transp"] > 0.95
