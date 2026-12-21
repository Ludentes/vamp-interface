#!/usr/bin/env bash
# Per-take measurements (as guide_singers_ru/ace/scripts/measure.sh): leak vs the take's own guide (guide-voice MFCC
# distance, accompaniment similarity acc_sim), pitch motion (in-note cents / vibrato share), note hits vs the guide's
# breath-free score MIDI. Needs the harness separation cache (run scripts/score.py first). All 32 takes, reused ones too.
set -euo pipefail
cd /home/newub/w/vamp-interface
S=exp_output/ace_k3_production
U="bash scripts/music_eval/uvrun.sh python"
python3 - "$S" <<'PY'
import sys; sys.path.insert(0, sys.argv[1] + "/scripts")
import arms as A
rows = ["label,audio,guide_audio"]; pm, nh = [], []
for arm, (song, k) in A.ARMS.items():
    S = A.SONGS[song]
    for s, lab, a, _ in A.takes(arm):
        rows.append(f"{lab},{a},{S['guide_audio']}"); pm.append(f"{lab}={a}"); nh.append(f"{lab}={a}={S['score']}")
open(sys.argv[1] + "/results/leak_rows.csv", "w").write("\n".join(rows) + "\n")
open(sys.argv[1] + "/results/pm_args.txt", "w").write(" ".join(pm))
open(sys.argv[1] + "/results/nh_args.txt", "w").write(" ".join(nh))
print(len(rows) - 1, "takes")
PY
$U $S/probes/guide_leak.py $S/results/leak_rows.csv $S/results/guide_leak.json
$U $S/probes/pitch_motion.py $(cat $S/results/pm_args.txt) > $S/results/take_pitch_motion.txt
$U $S/probes/take_note_hits.py $S/results/take_note_hits.json $(cat $S/results/nh_args.txt)
