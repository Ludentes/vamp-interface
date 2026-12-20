"""PROBE (FAILS = validity bug): timbre.hf_hnr_db looks up one f0 value per 93 ms STFT frame and classifies 4-8 kHz
bins as on/off harmonic with +-0.15 harmonic-number tolerance. At 4-8 kHz the harmonic index is 18-36 for 220 Hz, so
ordinary vibrato (+-50 cents) smears every harmonic over > 1 harmonic spacing within the window: a perfectly
harmonic (maximally 'buzzy') tone with vibrato scores like noise, and the metallic gate (<= 6 dB) cannot fire."""
import numpy as np
from scripts.music_eval import spectral as S

SR = 44100


def _vib_tone(dur=4.0, f0=220.0, depth_st=0.5, rate=5.5, harm=40):
    t = np.arange(int(dur * SR)) / SR
    inst = f0 * 2 ** (depth_st / 12 * np.sin(2 * np.pi * rate * t))
    ph = 2 * np.pi * np.cumsum(inst) / SR
    y = sum(np.sin(k * ph) / k for k in range(1, harm + 1))
    f0_track = f0 * 2 ** (depth_st / 12 * np.sin(2 * np.pi * rate * np.arange(int(dur / 0.01)) * 0.01))
    return (0.2 * y / np.abs(y).max()).astype(np.float32), f0_track


def test_vibrato_does_not_hide_harmonicity():
    flat, f_flat = _vib_tone(depth_st=0.0)
    vib, f_vib = _vib_tone(depth_st=0.5)
    a, b = S.timbre(flat, f_flat, SR), S.timbre(vib, f_vib, SR)
    print("hf_hnr flat", a["hf_hnr_db"], "vibrato", b["hf_hnr_db"])
    assert b["hf_hnr_db"] > a["hf_hnr_db"] - 6
