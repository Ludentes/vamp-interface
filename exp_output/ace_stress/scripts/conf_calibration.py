"""Is the MMS alignment confidence a usable filter on ACE output? In cover takes the guide's syllable times are a
(rough) truth where ACE follows the guide. Per word: max |onset error| of its syllables vs the guide score (after the
take's median offset), binned by the word's alignment confidence. Usage: python3 conf_calibration.py"""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
sys.path.insert(0, str(HERE))
from validate_probe import truth_from_score  # noqa: E402

pts = []
for l in (ARCH / "logs/gen_cover.jsonl").read_text().splitlines():
    r = json.loads(l)
    meta = json.loads((ARCH / "guides" / f"{r['lang']}_{r['guide']}_score.json").read_text())
    truth = truth_from_score(Path(meta["score_log"]), meta["bpm"])
    res = json.loads((ARCH / "results/probe" / f"{r['tag']}.json").read_text())
    tw = [t for t in truth if len(t["sylls"]) > 1]
    errs = []
    pairs = []
    ti = 0
    for w in res["words"]:
        hit = next((j for j in range(ti, min(ti + 6, len(tw))) if tw[j]["text"].endswith(w["word"])), None)
        if hit is None:
            continue
        ti = hit + 1
        e = [s["t0"] - ts[0] for s, ts in zip(w["sylls"], tw[hit]["sylls"])]
        pairs.append((w, e))
        errs += e
    off = 0.09     # the probe's constant onset offset measured on the guides themselves
    for w, e in pairs:
        pts.append((w["conf"], max(abs(x - off) for x in e), r["lang"]))
pts = np.array([(c, e) for c, e, _ in pts])
print("conf bin | n | median max-err (s) | frac within 0.15 s")
for lo, hi in [(0, .1), (.1, .2), (.2, .3), (.3, .4), (.4, .5), (.5, 1.01)]:
    m = (pts[:, 0] >= lo) & (pts[:, 0] < hi)
    if m.any():
        print(f"{lo:.1f}-{hi:.1f} | {m.sum()} | {np.median(pts[m, 1]):.2f} | {np.mean(pts[m, 1] < 0.15):.2f}")
(ARCH / "results/conf_calibration.json").write_text(json.dumps(pts.tolist()))
