"""Guide gate "note fidelity" (spike P1): does the pitch model keep every note on its score pitch?

For each sung note of a build (score.json vocal kinds, breaths skipped), the median pYIN f0 over the middle 60 % of
the note (times from the harness's openutau/vocal.phonemes.json, which are on the audio/vocal_dry.wav timeline)
minus the note's pitch (OpenUtau Tone + tuning), in cents. Gate: |median| <= 15 cents on >= 95 % of the voiced notes.
Notes with fewer than 3 voiced frames in the window are counted as unvoiced and left out of the share.
Usage: python note_fidelity.py OUT.json label=BUILD_DIR [label=BUILD_DIR ...]
"""
import json
import sys
from pathlib import Path

import librosa
import numpy as np

SR, HOP = 16000, 160
out_path = Path(sys.argv[1])
res = {}
for arg in sys.argv[2:]:
    lab, build = arg.split("=", 1)
    build = Path(build)
    ph = json.loads((build / "openutau/vocal.phonemes.json").read_text())
    kinds = [v["kind"] for v in json.loads((build / "logs/score.json").read_text())["vocal"]]
    assert len(kinds) == len(ph["notes"]), (len(kinds), len(ph["notes"]))
    y, _ = librosa.load(build / "audio/vocal_dry.wav", sr=SR, mono=True)
    f0, vf, vp = librosa.pyin(y, fmin=65, fmax=1100, sr=SR, frame_length=1024, hop_length=HOP)
    f0 = np.where(vp >= 0.5, f0, np.nan)
    rows = []
    for n, k in zip(ph["notes"], kinds):
        if k == "breath":
            continue
        a, b = n["note_ms"] / 1000, n["note_end_ms"] / 1000
        lo, hi = a + 0.2 * (b - a), a + 0.8 * (b - a)
        seg = f0[int(lo * SR / HOP):int(hi * SR / HOP)]
        seg = seg[~np.isnan(seg)]
        target = n["Tone"] + n.get("Tuning", 0) / 100
        dev = float(np.median(1200 * np.log2(seg / 440.0) + 6900 - 100 * target)) if len(seg) >= 3 else None
        rows.append({"index": n["index"], "tone": n["Tone"], "lyric": n["Lyric"], "dur_s": round(b - a, 3),
                     "dev_cents": None if dev is None else round(dev, 1)})
    d = np.array([r["dev_cents"] for r in rows if r["dev_cents"] is not None])
    within = float(np.mean(np.abs(d) <= 15))
    s = {"notes": len(rows), "voiced": int(len(d)), "unvoiced": len(rows) - int(len(d)),
         "share_within_15c": round(within, 3), "median_abs_dev": round(float(np.median(np.abs(d))), 1),
         "p95_abs_dev": round(float(np.percentile(np.abs(d), 95)), 1), "median_dev": round(float(np.median(d)), 1),
         "gate_pass": within >= 0.95,
         "worst": sorted([r for r in rows if r["dev_cents"] is not None], key=lambda r: -abs(r["dev_cents"]))[:8]}
    res[lab] = {"summary": s, "rows": rows}
    print(f"{lab:28s} notes={s['notes']:4d} voiced={s['voiced']:4d} within15={s['share_within_15c']:.3f} "
          f"med|dev|={s['median_abs_dev']:5.1f} p95|dev|={s['p95_abs_dev']:6.1f} med dev={s['median_dev']:+5.1f} "
          f"{'PASS' if s['gate_pass'] else 'FAIL'}", flush=True)
out_path.write_text(json.dumps(res, ensure_ascii=False, indent=1))
