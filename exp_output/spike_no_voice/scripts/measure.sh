#!/usr/bin/env bash
# Measurements for every arm whose takes exist: guide leak vs the A0 (Awata) guide, take pitch motion, note hits.
# The harness itself is scripts/score.py (spike takes); A0 / ANCHOR harness JSONs are reused (v1.4).
# Usage: measure.sh [ARM ...]   (default: all arms with takes)
set -euo pipefail
cd /home/newub/w/vamp-interface
S=exp_output/spike_no_voice
U="bash scripts/music_eval/uvrun.sh python"
arms="${*:-ANCHOR A0 A0K3 CawScar CcarSaw CcarScar SELF TREF CawSsine}"
python3 - "$S" $arms <<'PY'
import sys; sys.path.insert(0, sys.argv[1] + "/scripts")
import arms as A
rows = ["label,audio,guide_audio"]; pm, nh = [], []
for arm in sys.argv[2:]:
    for s, lab, a, _ in A.takes(arm):
        rows.append(f"{lab},{a},{A.A0_GUIDE}"); pm.append(f"{lab}={a}"); nh.append(f"{lab}={a}={A.SCORE}")
open(sys.argv[1] + "/results/leak_rows.csv", "w").write("\n".join(rows) + "\n")
open(sys.argv[1] + "/results/pm_args.txt", "w").write(" ".join(pm))
open(sys.argv[1] + "/results/nh_args.txt", "w").write(" ".join(nh))
print(len(rows) - 1, "takes")
PY
$U $S/probes/guide_leak.py $S/results/leak_rows.csv $S/results/guide_leak.json
$U $S/probes/pitch_motion.py $(cat $S/results/pm_args.txt) > $S/results/take_pitch_motion.txt
$U $S/probes/take_note_hits.py $S/results/take_note_hits.json $(cat $S/results/nh_args.txt)
