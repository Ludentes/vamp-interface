"""Which automatic measures agree with Kirill's blind ratings of the eight winners? (n = 8: exploratory.)

Measures: phrase-checker song features (on the spec), SongEval (on the YuE2 renders, mean of seeds 7 and 8),
spec adherence (sung_right, best of two seeds). Spearman rank correlation with the ratings.
Usage: ... grading_vs_ratings.py [PACK]  (ratings straight from that pack's ratings.csv)
Caveat: in the default pack Kirill rated plain-tone previews of the spec; SongEval and adherence see YuE2's rendering of it.
Run: uv run --no-project --with numpy --with scipy --with pronouncing python -I exp_output/song_spec/analysis/grading_vs_ratings.py
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from scripts.music_spec.phrase_check import check, from_spec, load_calibration  # noqa: E402
from scripts.music_spec.spec import load_draft  # noqa: E402

import csv  # noqa: E402
PACK = sys.argv[1] if len(sys.argv) > 1 else "winners-2026-12-20"  # plain-tone previews; the sung pack is the other
key = json.loads((REPO / f"exp_output/song_spec/listening/_keys/{PACK}.json").read_text())
ratings = {key[r["id"]]["draft"]: {"score": float(r["score (1-5)"])}
           for r in csv.DictReader(open(REPO / f"exp_output/song_spec/listening/{PACK}/ratings.csv"))
           if r["score (1-5)"].strip()}
se = json.loads((REPO / "exp_output/song_spec/songeval/result.json").read_text())
adh = json.loads((REPO / "exp_output/song_spec/adherence/batch.json").read_text())["takes"]
cal = load_calibration()
TAG = {"claude": ["claude", "claude-s8"], "kimi": ["kimi", "kimi-s8"]}
rows = []
for lid, rec in sorted(key.items()):
    d = rec["draft"]
    pool, stem = d.split("/")[-2], Path(d).stem
    r = check(from_spec(load_draft(REPO / d), d), cal)
    takes = [t for t in adh if t["draft"] == d]
    names = [t["take"] for t in takes]
    row = {"id": lid, "draft": d, "rating": ratings[d]["score"],
           "phrases_ok": r["share_phrases_ok"], "n_findings": len(r["findings"]),
           **{k: float(v) for k, v in r["song_features"].items() if isinstance(v, (int, float, bool)) and v is not None},
           **{f"songeval_{k.lower()}": float(np.mean([se[n][k] for n in names])) for k in next(iter(se.values()))},
           "sung_right_best": max(t["own"]["sung_right"] for t in takes)}
    rows.append(row)
y = [r["rating"] for r in rows]
out = []
for k in rows[0]:
    if k in ("id", "draft", "rating"):
        continue
    x = [r[k] for r in rows]
    if len(set(x)) < 2:
        continue
    rho, p = spearmanr(x, y)
    out.append((k, round(float(rho), 2), round(float(p), 3)))
out.sort(key=lambda t: -abs(t[1]))
print("measure                       rho    p   (n=8, ratings", y, ")")
for k, rho, p in out:
    print(f"{k:28s} {rho:+.2f} {p:.3f}")
(REPO / f"exp_output/song_spec/analysis/grading_vs_ratings.{PACK}.json").write_text(
    json.dumps({"rows": rows, "spearman": out}, indent=1, ensure_ascii=False))
