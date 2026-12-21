"""(Copied from exp_output/guide_singers_ru/ace; only the REPO depth changed.) Probe: does starting from the noised guide latent (--noise-start K) copy the guide's sound (the synthetic Awata
voice and the synthetic steady accompaniment) instead of ACE's own voice and piano? Listen-free proxies, per take:

  mix_sim   mean frame cosine similarity of log-mel spectra (64 bands, 50 ms hop) between the take and its guide,
            on the guide's time axis (no warp; the covers keep the guide's timing)
  acc_sim   same on the separated accompaniments (take accomp vs guide accomp: synthetic arpeggio vs ACE piano)
  voc_sim   same on the separated vocals (Awata vs ACE voice), frames where both are voiced-loud only
  voc_mfcc  distance between mean MFCC(2-13) vectors of the take vocal and the guide vocal (timbre, time-free)
Separation = the harness's cached audio-separator. Reference rows (a plain ACE take, the guide itself) calibrate.

Usage (harness env): bash scripts/music_eval/uvrun.sh python exp_output/ace_en_cover/probes/guide_leak.py ROWS.csv OUT.json
ROWS.csv columns: label,audio,guide_audio
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from scripts.music_eval.audio import SR, load, separate  # noqa: E402


def logmel(y):
    import librosa
    m = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=2048, hop_length=int(0.05 * SR), n_mels=64)
    return np.log(m + 1e-6)


def frame_cos(a, b, mask=None):
    n = min(a.shape[1], b.shape[1])
    a, b = a[:, :n], b[:, :n]
    a = a - a.mean(0, keepdims=True)
    b = b - b.mean(0, keepdims=True)
    c = (a * b).sum(0) / (np.linalg.norm(a, axis=0) * np.linalg.norm(b, axis=0) + 1e-9)
    if mask is not None:
        c = c[mask[:n]]
    return float(np.mean(c)) if len(c) else None


def loud(y, n):
    import librosa
    r = librosa.feature.rms(y=y, frame_length=2048, hop_length=int(0.05 * SR))[0][:n]
    db = 20 * np.log10(r + 1e-9)
    return db > np.percentile(db, 95) - 25


def mfcc_mean(y, mask_db=25):
    import librosa
    m = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=14, hop_length=int(0.05 * SR))
    keep = loud(y, m.shape[1])
    return m[2:14, keep[:m.shape[1]]].mean(1)


def main():
    rows = list(csv.DictReader(open(sys.argv[1])))
    out = {}
    cache = {}
    for r in rows:
        if r["guide_audio"] not in cache:
            gv, ga = separate(r["guide_audio"])
            gm = load(r["guide_audio"], SR, mono=True)
            cache[r["guide_audio"]] = (logmel(gm), logmel(ga), logmel(gv), gv, mfcc_mean(gv))
        GM, GA, GV, gv, gmf = cache[r["guide_audio"]]
        tv, ta = separate(r["audio"])
        tm = load(r["audio"], SR, mono=True)
        TV = logmel(tv)
        n = min(TV.shape[1], GV.shape[1])
        both = loud(tv, n) & loud(gv, n)
        out[r["label"]] = {"mix_sim": round(frame_cos(logmel(tm), GM), 3), "acc_sim": round(frame_cos(logmel(ta), GA), 3),
                           "voc_sim": round(frame_cos(TV, GV, both), 3),
                           "voc_mfcc_dist": round(float(np.linalg.norm(mfcc_mean(tv) - gmf)), 1)}
        print(r["label"], out[r["label"]], flush=True)
    Path(sys.argv[2]).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
