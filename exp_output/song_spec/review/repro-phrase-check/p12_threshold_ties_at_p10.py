"""Shows that the per-line p10 thresholds sit on mass points of the corpus distribution, so the strict '<' flag fires on far fewer than 10 % of real phrases and misses the case its text describes (e.g. an equal-length last note, a half-beat note running on)."""
import json
import sys
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
from scripts.music_spec.phrase_check import FLAGS, load_calibration

cal = load_calibration()
c = json.loads((REPO / "data/song_spec/phrase_corpus.json").read_text())
ph = [f for s in c["songs"] for f in s["phrase_features"]]
for feat, _, text in FLAGS:
    v = np.array([f[feat] for f in ph], float)
    p10 = cal[feat]["p10"]
    print(f"{feat:17s} p10={p10:<5g} flagged(<p10) {100*np.mean(v < p10):4.1f} %   exactly at p10 {100*np.mean(v == p10):4.1f} %   text: {text[:60]}")
