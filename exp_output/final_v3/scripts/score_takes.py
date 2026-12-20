"""Write the harness batch CSV for final_v3 takes (all, or those matching a glob) and run the harness on it.

Usage: python score_takes.py [GLOB] [--list-only]   (GLOB over takes/*.json tags, default '*')
CSV columns as scripts/music_eval: label,audio,lang,lyrics,score. Output: results/harness/<label>.json/.md + results.csv
(the harness's own batch outputs). Runs under systemd-run --scope MemoryMax=24G, as the harness report asks.
"""
import csv
import json
import subprocess
import sys
from pathlib import Path

ARCH = Path(__file__).resolve().parents[1]
REPO = ARCH.parents[1]

pat = next((a for a in sys.argv[1:] if not a.startswith("--")), "*")
rows = []
for f in sorted((ARCH / "takes").glob(f"{pat}.json")):
    m = json.loads(f.read_text())
    if m.get("status") != "success":
        continue
    rows.append({"label": m["tag"], "audio": m["audio"], "lang": m["song"].split("_")[-1],
                 "lyrics": str(REPO / m["lyrics_file"]), "score": m.get("score_midi") or ""})
extra = ARCH / "results/extra_batch.csv"   # finals / guides / references added by hand
if extra.exists() and pat == "*":
    rows += list(csv.DictReader(extra.open()))
out = ARCH / "results/harness"
out.mkdir(parents=True, exist_ok=True)
lst = ARCH / "results" / f"batch_{pat.replace('*', 'ALL')}.csv"
with lst.open("w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["label", "audio", "lang", "lyrics", "score"])
    w.writeheader()
    w.writerows(rows)
print(len(rows), "rows ->", lst)
if "--list-only" not in sys.argv:
    cmd = ["systemd-run", "--user", "--scope", "-p", "MemoryMax=24G", "bash", str(REPO / "scripts/music_eval/uvrun.sh"),
           "python", "-m", "scripts.music_eval.evaluate", "--batch", str(lst), "--out-dir", str(out)]
    sys.exit(subprocess.run(cmd, cwd=REPO).returncode)
