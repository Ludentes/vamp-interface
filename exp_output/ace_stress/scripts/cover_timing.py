"""Does the cover take keep the guide's syllable timing? Probe syllable onsets of each cover take vs the guide score.
No GPU (reads results/probe). Usage: python3 cover_timing.py"""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
sys.path.insert(0, str(HERE))
from validate_probe import truth_from_score, compare  # noqa: E402

rows = []
for l in (ARCH / "logs/gen_cover.jsonl").read_text().splitlines():
    r = json.loads(l)
    if r.get("status") != "success":
        continue
    meta = json.loads((ARCH / "guides" / f"{r['lang']}_{r['guide']}_score.json").read_text())
    res = json.loads((ARCH / "results/probe" / f"{r['tag']}.json").read_text())
    for w in res["words"]:        # judge timing on all words, confident or not
        w["low_conf"] = False
    s, _ = compare(res, truth_from_score(Path(meta["score_log"]), meta["bpm"]), r["tag"])
    rows.append(s)
    print(r["tag"], s.get("onset_offset_s"), s.get("onset_abs_err_median_s"), s.get("onset_within_100ms"))
(ARCH / "results/cover_timing.json").write_text(json.dumps(rows, indent=1))
