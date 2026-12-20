"""PROBE (FAILS = bug): spectral.room uses hop=0.005 s but frame_db's hop is int(0.005*44100)=220 samples
(4.9887 ms); frame index -> seconds drifts 0.23 %, ~0.4 s at 170 s. tail_db (and tail_db_late, the 'reverb builds up
late' metric) then measures silence/silence: the same dry phrases give -130 dB at t=0 and 0 dB at t=170 s."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).parent))
import numpy as np
from _helpers import SR, tone
from scripts.music_eval import spectral as S
from scripts.music_eval.audio import vocal_segments


def _dry_phrases():
    out = []
    for _ in range(4):
        out += [tone(220, 1.0), np.zeros(int(1.5 * SR), np.float32)]
    return np.concatenate(out)


def test_tail_db_independent_of_song_position():
    y = _dry_phrases()
    early = S.room(y, vocal_segments(y, SR), SR)
    z = np.concatenate([np.zeros(170 * SR, np.float32), y])
    late = S.room(z, vocal_segments(z, SR), SR)
    assert early["tail_db"] < -60
    assert late["tail_db"] < -60, late["tail_db"]
