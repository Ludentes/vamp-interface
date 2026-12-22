#!/usr/bin/env bash
# Note hits and guide-copy (leak) for the takes of a song matching GLOB (default cov_*). Usage: probes.sh SONG [GLOB [SUFFIX]]
cd /home/newub/w/vamp-interface
F=exp_output/fundamentals_acceptance; song=$1; G=${2:-cov_*}; SUF=${3:-}; C=$F/$song/cover; mkdir -p $C/results
args=$(python3 -c "
import json,glob
for f in sorted(glob.glob('$C/takes/$G.json')):
    m=json.load(open(f)); print(f\"{m['tag']}={m['audio']}={m['score_midi']}\")")
systemd-run --user --scope -p MemoryMax=24G bash scripts/music_eval/uvrun.sh python -I $F/scripts/take_note_hits.py $C/results/note_hits$SUF.json $args 2>&1 | tail -n 3
python3 - $C "$G" $SUF <<'PY'
import csv, glob, json, sys
C = sys.argv[1]
rows = []
for f in sorted(glob.glob(f"{C}/takes/{sys.argv[2]}.json")):
    m = json.load(open(f))
    if m.get("status") == "success":
        rows.append({"label": m["tag"], "audio": m["audio"], "guide_audio": m["guide_audio"]})
with open(f"{C}/results/leak_rows{sys.argv[3] if len(sys.argv) > 3 else ''}.csv", "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["label", "audio", "guide_audio"]); w.writeheader(); w.writerows(rows)
PY
systemd-run --user --scope -p MemoryMax=24G bash scripts/music_eval/uvrun.sh python -I $F/scripts/guide_leak.py $C/results/leak_rows$SUF.csv $C/results/leak$SUF.json 2>&1 | tail -n 3
