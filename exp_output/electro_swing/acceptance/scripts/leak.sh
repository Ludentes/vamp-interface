#!/usr/bin/env bash
# Guide-copy probe (probes/guide_leak.py, copied from guide_pitch_ru) and in-note pitch motion (probes/pitch_motion.py)
# on every take matching GLOB, each against its own guide. Usage: leak.sh GLOB OUT_NAME
cd /home/newub/w/vamp-interface
A=exp_output/electro_swing/acceptance
python3 - "$1" "$A/results/leak_rows_$2.csv" <<'PY'
import csv, glob, json, sys
rows = []
for f in sorted(glob.glob(f"exp_output/electro_swing/acceptance/takes/{sys.argv[1]}.json")):
    m = json.load(open(f))
    if m.get("status") == "success":
        rows.append({"label": m["tag"], "audio": m["audio"], "guide_audio": m["guide_audio"]})
with open(sys.argv[2], "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["label", "audio", "guide_audio"]); w.writeheader(); w.writerows(rows)
PY
systemd-run --user --scope -p MemoryMax=24G bash scripts/music_eval/uvrun.sh python -I $A/probes/guide_leak.py \
  $A/results/leak_rows_$2.csv $A/results/leak_$2.json 2>&1 | grep -v 'it/s\|Downloading\|Installed' | tail -n 40
pm=$(python3 -c "
import csv
for r in csv.DictReader(open('$A/results/leak_rows_$2.csv')): print(f\"{r['label']}={r['audio']}\")")
uv run --no-project --with librosa --with numpy python -I $A/probes/pitch_motion.py $pm > $A/results/pitch_motion_$2.txt 2>&1
cat $A/results/pitch_motion_$2.txt | grep -v '^#' | tail -n 40
