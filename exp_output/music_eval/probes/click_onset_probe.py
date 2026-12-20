"""The LPC click detector (spectral.clicks) fires 58-85 times per song on the winners-sung preview pack, at a steady
~0.23 s spacing: drum/percussion attacks, not clicks. Probe: for every hit, the level change across it
(RMS of the 50 ms after minus the 50 ms before, dB). A click adds almost no energy, so the change stays near 0; an
attack jumps. Prints the distribution for injected clicks (A_clicks_20), clean songs and the sung pack.

    CUDA_VISIBLE_DEVICES="" bash scripts/music_eval/uvrun.sh python exp_output/music_eval/probes/click_onset_probe.py
"""
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from scripts.music_eval.spectral import clicks  # noqa: E402

FILES = {
    "A_clicks_20": "exp_output/music_eval/audio/deg/A_clicks_20.flac",
    "A_clean": "exp_output/music_eval/audio/deg/A_clean.flac",
    "s102": "exp_output/ace_pauses/audio/picks/umka_en_ace_v2_72s_s102.flac",
    "sung_L01": "exp_output/song_spec/listening/winners-sung-2026-12-20/L01.wav",
    "sung_L08": "exp_output/song_spec/listening/winners-sung-2026-12-20/L08.wav",
}
for name, rel in FILES.items():
    p = ROOT / rel
    if not p.exists():
        print(name, "missing", rel)
        continue
    x, sr = sf.read(str(p), always_2d=True, dtype="float32")
    m = x.mean(1)
    w = int(0.05 * sr)
    jumps = []
    for t in clicks(x, sr):
        i = int(t * sr)
        pre = m[max(0, i - w - 2):max(1, i - 2)]
        post = m[i + 3:i + 3 + w]
        jumps.append(10 * np.log10((np.mean(post ** 2) + 1e-12) / (np.mean(pre ** 2) + 1e-12)))
    j = np.array(jumps)
    if len(j):
        print(f"{name:12s} hits {len(j):3d}  jump dB p10 {np.percentile(j, 10):5.1f} median {np.median(j):5.1f} "
              f"p90 {np.percentile(j, 90):5.1f}  n(jump<3dB) {int(np.sum(j < 3))}", flush=True)
    else:
        print(f"{name:12s} hits 0")
