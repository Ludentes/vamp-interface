"""Narrow peaks of the long-term average spectrum (2-10 kHz) of a vocal file, over voiced frames:
frequency, height above the 1/3-octave-ish smoothed LTAS. usage: ltas_peaks.py FILE [FILE ...]"""
import sys
import numpy as np, librosa, soundfile as sf
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks
for path in sys.argv[1:]:
    y, sr = sf.read(path, always_2d=True, dtype="float32"); y = y.mean(1)
    S = np.abs(librosa.stft(y, n_fft=8192, hop_length=2048)) ** 2
    f = librosa.fft_frequencies(sr=sr, n_fft=8192)
    tot = S.sum(0); keep = tot > np.percentile(tot, 40)
    l = 10 * np.log10(S[:, keep].mean(1) + 1e-15)
    d = l - uniform_filter1d(l, 49)
    band = (f > 2000) & (f < 10000)
    pk, pr = find_peaks(np.where(band, d, -99), height=6, distance=20)
    print(path.split("/")[-1], [(int(f[p]), round(float(d[p]), 1)) for p in pk[np.argsort(-d[pk])][:8]])
