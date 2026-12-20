"""Smoke probe for the weak-start complaint (the harness's energy-arc metric is the real one).
Per take: first vocal onset (separated stem, RMS > 10% of its p95), mixture loudness of the first 20 s relative to
the median 5 s window of the whole take (dB), longest vocal-silent stretch after the first onset (s).
Usage: python probe_start.py MIX.flac VOCALS.flac [MIX VOCALS ...]"""
import sys
import librosa
import numpy as np

def rms(path, hop=0.1):
    y, sr = librosa.load(path, sr=22050, mono=True)
    h = int(sr * hop)
    return np.array([np.sqrt(np.mean(y[i:i + h] ** 2) + 1e-12) for i in range(0, len(y) - h, h)])

a = sys.argv[1:]
for mix, voc in zip(a[::2], a[1::2]):
    m, v = rms(mix), rms(voc)
    on = v > 0.1 * np.percentile(v, 95)
    first = np.argmax(on) * 0.1
    w = np.convolve(m ** 2, np.ones(50) / 50, "valid") ** 0.5
    head = 20 * np.log10(np.sqrt(np.mean(m[:200] ** 2)) / np.median(w))
    gaps, run = [], 0
    for x in on[np.argmax(on):]:
        run = 0 if x else run + 1
        gaps.append(run)
    print(f"{mix.rsplit('/', 1)[-1]:62s} first_vocal_s={first:5.1f} first20s_vs_median_dB={head:+5.1f} "
          f"longest_vocal_gap_s={max(gaps) * 0.1:5.1f} dur_s={len(m) * 0.1:5.1f}")
