"""PROBE (FAILS = bug): pitch._onsets_from_f0 updates `prev` to the current frame whenever the step is <= 0.7 st,
so a legato note change that crepe/Viterbi renders as a glide over a few 10 ms frames (each step < 0.7 st) never
produces an onset. Sung legato phrases (no rest between notes) lose almost every onset -> onset_f1 near 0.5 or below
even for a perfect performance. Synthetic tests pass only because their notes are separated by 50 ms rests."""
import numpy as np
from scripts.music_eval import pitch as P


def test_legato_glide_onsets_detected():
    notes = [60, 62, 64, 65, 67, 65, 64, 62] * 3
    vm = []
    for i, p in enumerate(notes):
        prev = notes[i - 1] if i else p
        glide = np.linspace(prev, p, 5)[1:] if i else []   # 40 ms glide, 0.5 st per frame for a whole tone
        vm += list(glide) + [p] * 46
    vm = np.array(vm, float)
    on = P._onsets_from_f0(vm, P.HOP_S)
    assert len(on) >= 0.8 * len(notes), (len(on), len(notes))
