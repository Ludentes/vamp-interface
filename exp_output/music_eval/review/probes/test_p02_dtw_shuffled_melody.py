"""PROBE (FAILS = bug): the DTW (band 25 % of the song, free horizontal/vertical steps, 0-cost rest-rest cells) lets
a melody made of the right notes in the WRONG ORDER reach pitch_acc_50c 0.50-0.70; the melody_pitch gate is 0.60.
Unwarped chance agreement for these shuffles is ~0.2."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).parent))
import numpy as np
from _helpers import NOTES, f0_from_notes
from scripts.music_eval import pitch as P


def test_shuffled_note_order_fails_the_gate():
    rng = np.random.default_rng(3)
    pitches = [p for *_, p in NOTES]
    accs = []
    for _ in range(5):
        perm = rng.permutation(pitches)
        other = [(a, b, int(q)) for (a, b, _), q in zip(NOTES, perm)]
        accs.append(P.melody(f0_from_notes(other, 20), NOTES)["pitch_acc_50c"])
    assert max(accs) < 0.45, accs
