"""Finish a jingle take: cut START..START+LENGTH, short fade in, fade out, then make_listen.py sets the loudness and writes the MP3.
Usage: finish.py TAKE START LENGTH FADE_OUT OUT.wav"""
import glob, sys
from pathlib import Path
import numpy as np, soundfile as sf
R = Path(__file__).resolve().parents[1]; t, s, n, f, out = sys.argv[1], *map(float, sys.argv[2:5]), sys.argv[5]
x, sr = sf.read(glob.glob(f"{R}/audio/cover/{t}_*.flac")[0], always_2d=True)
x = x[int(s * sr):int((s + n) * sr)]; a, b = int(.01 * sr), int(f * sr)
x[:a] *= np.linspace(0, 1, a)[:, None]; x[-b:] *= np.cos(np.linspace(0, np.pi / 2, b))[:, None] ** 2
sf.write(out, x, sr, subtype="PCM_24")
