"""Objective per-stage audio diagnostics for a pipeline run directory.

For each stage file: peak, clipped samples, integrated loudness (LUFS), crest factor, clicks (sample-to-sample
jumps far above the local norm) with timestamps, energy near RVC chunk boundaries, band energies, stereo correlation.

Usage: uv run --with soundfile --with numpy --with scipy --with pyloudnorm python analyze_audio.py <run_dir> [...]
Writes <run_dir>/diagnostics.json and prints a table.
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pyloudnorm as pyln
import soundfile as sf
from scipy.signal import resample_poly, welch

STAGES = ["8_1_song", "12_2_vocals", "13_2_instruments", "33_3_vocals_rvc", "44_4_final", "5_vocal_repaired", "6_master"]
BANDS = [(20, 120), (120, 500), (500, 2000), (2000, 6000), (6000, 12000), (12000, 20000)]


def clicks(mono, sr, k=12.0, win=2048):
    d = np.abs(np.diff(mono))
    # robust local scale: rolling median of |diff|
    pad = np.pad(d, (win // 2, win // 2), mode="edge")
    idx = np.arange(0, len(d), win)
    med = np.array([np.median(pad[i:i + win]) for i in idx])
    scale = np.repeat(med, win)[: len(d)] + 1e-6
    hits = np.where(d > k * scale * 10)[0]
    # merge hits within 10 ms
    events, last = [], -10**9
    for h in hits:
        if h - last > sr // 100:
            events.append(round(h / sr, 3))
        last = h
    return events


def analyze(path):
    x, sr = sf.read(path, always_2d=True)
    mono = x.mean(1)
    peak = float(np.abs(x).max())
    rms = float(np.sqrt((mono ** 2).mean()))
    f, p = welch(mono, sr, nperseg=8192)
    tot = p.sum()
    bands = {f"{lo}-{hi}": round(float(10 * np.log10(p[(f >= lo) & (f < hi)].sum() / tot + 1e-12)), 1) for lo, hi in BANDS}
    ev = clicks(mono, sr)
    return {
        "sr": sr, "channels": x.shape[1], "seconds": round(len(x) / sr, 3),
        "peak_dbfs": round(20 * np.log10(peak + 1e-12), 2),
        "true_peak_dbtp": round(20 * np.log10(np.abs(resample_poly(x, 4, 1, axis=0)).max() + 1e-12), 2),
        "clipped_samples": int((np.abs(x) >= 0.999).sum()),
        "lufs": round(float(pyln.Meter(sr).integrated_loudness(x)), 1),
        "crest_db": round(20 * np.log10(peak / (rms + 1e-12)), 1),
        "clicks": len(ev), "click_times": ev[:40],
        "clicks_near_30s_boundaries": [t for t in ev if min(abs(t - b) for b in (30, 60, 90)) < 0.05],
        "band_db_rel": bands,
        "stereo_corr": round(float(np.corrcoef(x[:, 0], x[:, 1])[0, 1]), 3) if x.shape[1] == 2 else None,
    }


def main():
    for run in sys.argv[1:]:
        out = {}
        for st in STAGES:
            files = sorted(glob.glob(f"{run}/{st}_*.flac"))
            if files:
                out[st] = analyze(files[-1])
        Path(run, "diagnostics.json").write_text(json.dumps(out, indent=1))
        print(f"\n### {run}")
        print(f"{'stage':18} {'sr':>6} ch {'peak':>6} {'TP':>6} {'clip':>6} {'LUFS':>6} {'crest':>5} {'clicks':>6} {'@30s':>4} {'corr':>6}  bands(dB rel) 20-120/120-500/0.5-2k/2-6k/6-12k/12-20k")
        for st, d in out.items():
            b = "/".join(str(v) for v in d["band_db_rel"].values())
            print(f"{st:18} {d['sr']:>6} {d['channels']:>2} {d['peak_dbfs']:>6} {d['true_peak_dbtp']:>6} {d['clipped_samples']:>6} {d['lufs']:>6} "
                  f"{d['crest_db']:>5} {d['clicks']:>6} {len(d['clicks_near_30s_boundaries']):>4} {str(d['stereo_corr']):>6}  {b}")
            if d["clicks"]:
                print(f"{'':18} click times: {d['click_times'][:15]}")


if __name__ == "__main__":
    main()
