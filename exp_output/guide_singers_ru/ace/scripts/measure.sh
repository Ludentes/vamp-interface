#!/usr/bin/env bash
# Measurements per take (as spike_no_voice/scripts/measure.sh): leak vs the Awata guide (Awata distance, acc sim),
# leak vs the take's own guide (own-guide distance), pitch motion, note hits. Harness = scripts/score.py.
# Usage: measure.sh [ARM ...]   (default: all arms)
set -euo pipefail
cd /home/newub/w/vamp-interface
S=exp_output/guide_singers_ru/ace
U="bash scripts/music_eval/uvrun.sh python"
arms="${*:-AW_K2 AW_K3 OKB_K2 OKB_K3 OKA_K2 OKA_K3}"
python3 - "$S" $arms <<'PY'
import sys; sys.path.insert(0, sys.argv[1] + "/scripts")
import arms as A
rows, own = ["label,audio,guide_audio"], ["label,audio,guide_audio"]; pm, nh = [], []
for arm in sys.argv[2:]:
    for s, lab, a, _ in A.takes(arm):
        rows.append(f"{lab},{a},{A.AW_GUIDE}"); own.append(f"{lab},{a},{A.ARMS[arm][2]}")
        pm.append(f"{lab}={a}"); nh.append(f"{lab}={a}={A.SCORE}")
open(sys.argv[1] + "/results/leak_rows.csv", "w").write("\n".join(rows) + "\n")
open(sys.argv[1] + "/results/leak_rows_own.csv", "w").write("\n".join(own) + "\n")
open(sys.argv[1] + "/results/pm_args.txt", "w").write(" ".join(pm))
open(sys.argv[1] + "/results/nh_args.txt", "w").write(" ".join(nh))
print(len(rows) - 1, "takes")
PY
$U $S/probes/guide_leak.py $S/results/leak_rows.csv $S/results/guide_leak.json
$U $S/probes/guide_leak.py $S/results/leak_rows_own.csv $S/results/guide_leak_own.json
$U $S/probes/pitch_motion.py $(cat $S/results/pm_args.txt) > $S/results/take_pitch_motion.txt
$U $S/probes/take_note_hits.py $S/results/take_note_hits.json $(cat $S/results/nh_args.txt)
