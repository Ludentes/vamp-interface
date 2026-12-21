"""Falsifier for idea 2 (adversarial review): ru_orig (ace_direct clip, RU s1 l8 Awata guide) pitch-shifted by
-12, -6, +6, +12 semitones (librosa, as ace_direct did for +-1/+-2), first 40 s, to audio/clips/*.npy.
Run: nice -n 15 .venv-music/bin/python -I shift_prep.py"""
from pathlib import Path
import numpy as np, librosa
A = Path(__file__).resolve().parents[1]
src = A.parents[0] / "ace_direct/audio/clips/ru_orig.npy"
x = np.load(src)[..., : 40 * 48000]
for st in (-12, -6, 6, 12):
    y = np.stack([librosa.effects.pitch_shift(c, sr=48000, n_steps=st) for c in x]).astype(np.float32)
    np.save(A / f"audio/clips/ru_orig_ps{st:+d}.npy", y); print(st, y.shape, flush=True)
