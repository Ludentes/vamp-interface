"""Scratch wrapper (not a change to scripts/): guide.py --acc texture with the band gated to the gaps between sung notes.
Usage: PYTHONPATH=. python gap_guide.py BUILD NAME OUT --acc texture"""
import sys, numpy as np
from scipy.ndimage import binary_dilation, uniform_filter1d
from scripts.music_symbolic import guide as G
def gate(voice, band, *a, **k):
    h = int(.02 * G.SR); n = len(voice) // h + 1
    v = np.pad(voice, (0, n * h - len(voice))).reshape(n, h); db = 20 * np.log10(np.sqrt((v ** 2).mean(1)) + 1e-9)
    sung = binary_dilation(db > np.percentile(db, 99) - 40, iterations=3)
    g = uniform_filter1d(np.repeat((~sung).astype(float), h)[:len(voice)], int(.04 * G.SR))
    print("gap share", round(float((~sung).mean()), 3), flush=True); return band * g
G.carve = gate
sys.argv = ["guide"] + sys.argv[1:]; G.main()
