"""PROBE (FAILS = bug): a render where no vocal is detected (instrumental / silent vocal stem) gets
first_vocal_s=None and longest_vocal_gap_s=None, so gates 'first_vocal' and 'longest_vocal_gap' are skipped
('absent metric') and outro_s=0.0 passes. Without lyrics/score it fails nothing structural."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).parent))
import numpy as np
from _helpers import SR, tone
from scripts.music_eval import gates as G
from scripts.music_eval import spectral as S


def test_vocal_less_render_fails_a_gate():
    mix = tone(220, 60)                          # loud accompaniment, no vocal at all
    vocal = np.zeros_like(mix)
    segs = []
    res = {"lang": "en", "dims": {"structure": S.structure(segs, mix, SR), "start": S.start(mix, vocal, segs, SR)}}
    g = G.check(res)
    assert "first_vocal" in g["failed"] or "longest_vocal_gap" in g["failed"], g
