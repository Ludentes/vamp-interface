#!/usr/bin/env bash
# Keep scoring: every pass builds the batch of takes that have no harness JSON yet and runs the harness on it.
cd /home/newub/w/vamp-interface
A=exp_output/final_v3
while true; do
  ls $A/takes/*.json | xargs -n1 basename | sed 's/\.json$//' | while read t; do [ -f $A/results/harness/$t.json ] || [ -f $A/results/harness/$t.error.txt ] || echo $t; done > $A/results/pending.txt  # an .error.txt counts as done (review r2 M3)
  n=$(wc -l < $A/results/pending.txt)
  if [ "$n" -gt 0 ]; then
    python3 - <<'PY'
import csv, json
from pathlib import Path
A = Path("exp_output/final_v3"); R = Path.cwd()
rows = []
for t in (A / "results/pending.txt").read_text().split():
    m = json.loads((A / "takes" / f"{t}.json").read_text())
    if m.get("status") == "success":
        rows.append({"label": t, "audio": m["audio"], "lang": m["song"].split("_")[-1],
                     "lyrics": str(R / m["lyrics_file"]), "score": m.get("score_midi") or ""})
with (A / "results/batch_pending.csv").open("w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["label", "audio", "lang", "lyrics", "score"]); w.writeheader(); w.writerows(rows)
PY
    systemd-run --user --scope -p MemoryMax=24G bash scripts/music_eval/uvrun.sh python -m scripts.music_eval.evaluate \
      --batch $A/results/batch_pending.csv --out-dir $A/results/harness
  fi
  [ -f $A/results/STOP_SCORE_LOOP ] && exit 0
  sleep 60
done
