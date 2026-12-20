"""Why does f0 register disagree with Kirill's "the voice is too high" (symbolic songs) when their f0 is *lower* than
ACE's? Hypothesis: perceived height follows brightness/formants, not f0. Measures on the cached separated vocals of
the baseline songs (CPU, no models): spectral centroid and 85 % roll-off on vocal-active frames, plus the f0
register from the harness JSON.

    bash scripts/music_eval/uvrun.sh python exp_output/music_eval/probes/perceived_height.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from scripts.music_eval.audio import SR, cache_dir, vocal_segments  # noqa: E402

out = {}
for p in sorted((ROOT / "exp_output/music_eval/results/baseline").glob("*.json")):
    r = json.loads(p.read_text())
    z = np.load(cache_dir() / "sep" / f"{r['sha256']}.npz")
    v = z["vocal"]
    import librosa
    S = np.abs(librosa.stft(v, n_fft=2048, hop_length=512))
    t = librosa.frames_to_time(np.arange(S.shape[1]), sr=SR, hop_length=512)
    act = np.zeros(S.shape[1], bool)
    for a, b in vocal_segments(v, SR):
        act |= (t >= a) & (t < b)
    cen = librosa.feature.spectral_centroid(S=S, sr=SR)[0][act]
    roll = librosa.feature.spectral_rolloff(S=S, sr=SR, roll_percent=0.85)[0][act]
    out[r["label"]] = {"centroid_hz": round(float(np.median(cen)), 0), "rolloff85_hz": round(float(np.median(roll)), 0),
                       "f0_median_midi": r["dims"]["register"].get("f0_median_midi"),
                       "f0_p90_midi": r["dims"]["register"].get("f0_p90_midi")}
    print(r["label"].ljust(22), out[r["label"]], flush=True)
(ROOT / "exp_output/music_eval/results/perceived_height.json").write_text(json.dumps(out, indent=1))
