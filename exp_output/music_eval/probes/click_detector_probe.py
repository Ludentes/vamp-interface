"""Click detector v1 (|diff| > 120x local median, mono, resampled) missed 5/5 injected clicks in A_clicks_5 and
found 6 in the symbolic en_s5 master that the QC (same detector, native rate) found 0 in. This probe compares v1
with a v2 candidate on the injected-click files (ground truth in probes/degradations.csv) and on clean songs.

v2: per channel at the native rate, residual r = x - median_filter(x, 7 samples) (a click is a 1-3 sample spike
the median removes; tones and onsets are smooth on that scale); a click is |r| > K x local robust scale (median
|r| over 23 ms, times 1.4826) and > -40 dBFS absolute; merged within 10 ms.

    bash scripts/music_eval/uvrun.sh python exp_output/music_eval/probes/click_detector_probe.py
"""
from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from scripts.music_eval import spectral as S  # noqa: E402


def v2(x: np.ndarray, sr: int, k: float = 12.0) -> list[float]:
    from scipy.ndimage import median_filter, uniform_filter1d
    ev = []
    for ch in x.T:
        r = ch - median_filter(ch, size=7)
        a = np.abs(r)
        w = int(0.023 * sr)
        scale = 1.4826 * median_filter(a[::8], size=max(3, w // 8))   # decimated running median for speed
        scale = np.repeat(scale, 8)[: len(a)] + 1e-5
        hits = np.where((a > k * scale) & (a > 0.01))[0]
        ev += list(hits / sr)
    ev.sort()
    out, last = [], -1.0
    for t in ev:
        if t - last > 0.01:
            out.append(round(float(t), 3))
        last = t
    return out


def v3(x: np.ndarray, sr: int, k: float = 12.0, order: int = 24, block: int = 2048) -> list[float]:
    """LPC residual (classical declicker): per 2048-sample block fit an order-24 LPC on the block, filter, and flag
    samples whose residual exceeds k x the block's robust residual scale (1.4826 x median |e|) and 0.01 abs."""
    import librosa
    from scipy.signal import lfilter
    ev = []
    for ch in x.T.astype(np.float64):
        for b0 in range(0, len(ch) - block, block):
            seg = ch[b0:b0 + block]
            if np.max(np.abs(seg)) < 1e-3:
                continue
            try:
                a = librosa.lpc(seg + 1e-9 * np.random.default_rng(0).standard_normal(block), order=order)
            except Exception:  # noqa: BLE001
                continue
            e = lfilter(a, [1.0], seg)[order:]
            sc = 1.4826 * np.median(np.abs(e)) + 1e-9
            hits = np.where((np.abs(e) > k * sc) & (np.abs(e) > 0.01))[0]
            ev += list((b0 + order + hits) / sr)
    ev.sort()
    out, last = [], -1.0
    for t in ev:
        if t - last > 0.01:
            out.append(round(float(t), 3))
        last = t
    return out


def score(found, truth, tol=0.02):
    tp = sum(any(abs(f - t) <= tol for f in found) for t in truth)
    return tp, len(found) - sum(any(abs(f - t) <= tol for t in truth) for f in found)


truth = {}
for r in csv.DictReader(open(ROOT / "exp_output/music_eval/probes/degradations.csv")):
    if r["label"].startswith("A_clicks"):
        truth[r["audio"]] = [float(v) for v in re.findall(r"[\d.]+", r["note"].split("at", 1)[1])]
files = list(truth) + [str(ROOT / p) for p in (
    "exp_output/music_symbolic/finals/umka_en_ace_reference_best_of_16.flac",
    "exp_output/music_symbolic/finals/umka_ru_ace_reference_best_of_16.flac",
    "exp_output/music_symbolic/finals/umka_en_final_en_s5.flac",
    "exp_output/music_symbolic/finals/umka_ru_final_ru_s5.flac",
    "exp_output/music_symbolic/finals/umka_en_alt_candidate_en_S2.flac",
    "exp_output/music_symbolic/finals/umka_ru_alt_candidate_ru_S3.flac",
    "exp_output/ace_pauses/audio/picks/umka_en_ace_v2_72s_s102.flac")]
for f in files:
    x, sr = sf.read(f, always_2d=True, dtype="float32")
    old = S.artifacts(x.mean(1), sr)["click_times"]
    for k in (8.0, 12.0, 20.0):
        new = v3(x, sr, k * 1.5)
        t = truth.get(f)
        tag = f"tp {score(new, t)[0]}/{len(t)} fp {score(new, t)[1]}" if t else f"n {len(new)}"
        print(Path(f).name[:34].ljust(34), f"k={k:<4}", tag, new[:6], flush=True)
    print(" " * 34, "v1", f"tp {score(old, truth[f])[0]}/{len(truth[f])}" if f in truth else f"n {len(old)}")
