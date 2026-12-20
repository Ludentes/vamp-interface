"""Alignment-free check: does each cover take follow its guide's melody and rhythm?
Pitch (torchcrepe) of the take's separated vocal vs the guide's dry CHiAKi vocal, frame by frame (10 ms):
  voiced_recall = P(take voiced | guide voiced); pitch_50c = P(|diff| < 50 cents, octave-folded | both voiced).
Usage: bash scripts/music_eval/uvrun.sh python exp_output/ace_stress/scripts/cover_adherence.py
Writes results/cover_adherence.json."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
sys.path.insert(0, str(HERE))
import probe  # noqa: E402  (sets MUSIC_EVAL_CACHE)
import librosa
sys.path.insert(0, str(HERE.parents[2]))
from scripts.music_eval import audio as A

def track(v):
    v16 = librosa.resample(v, orig_sr=A.SR, target_sr=16000).astype(np.float32)
    v16 = v16 / (np.abs(v16).max() + 1e-9) * 0.9
    s, per = probe.pitch_track(v16)
    db = probe.frame_db(v16)
    n = min(len(s), len(db))
    return s[:n], (per[:n] > 0.35) & (db[:n] > np.percentile(db[:n], 95) - 35)

guides = {}
rows = []
for l in (ARCH / "logs/gen_cover.jsonl").read_text().splitlines():
    r = json.loads(l)
    if r.get("status") != "success":
        continue
    key = (r["lang"], r["guide"])
    if key not in guides:
        meta = json.loads((ARCH / "guides" / f"{r['lang']}_{r['guide']}_score.json").read_text())
        guides[key] = track(A.load(meta["vocal_wav"]))
    gs, gv = guides[key]
    ts, tv = track(A.separate(ARCH / "audio" / r["audio"])[0])
    n = min(len(gs), len(ts))
    gs, gv, ts, tv = gs[:n], gv[:n], ts[:n], tv[:n]
    both = gv & tv
    d = np.abs(((ts - gs) + 6) % 12 - 6)
    row = {"tag": r["tag"], "voiced_recall": round(float(tv[gv].mean()), 3) if gv.any() else None,
           "pitch_50c": round(float((d[both] < 0.5).mean()), 3) if both.any() else None,
           "take_voiced_frac": round(float(tv.mean()), 3)}
    rows.append(row)
    print(row, flush=True)
(ARCH / "results/cover_adherence.json").write_text(json.dumps(rows, indent=1))
