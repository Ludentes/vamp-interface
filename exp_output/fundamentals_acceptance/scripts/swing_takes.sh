#!/usr/bin/env bash
# Swing ratio (mix) of every take of a song. Usage: swing_takes.sh SONG BPM
cd /home/newub/w/vamp-interface
F=exp_output/fundamentals_acceptance; C=$F/$1/cover
args=$(python3 -c "
import json,glob
for f in sorted(glob.glob('$C/takes/cov_*.json')):
    m=json.load(open(f)); print(f\"{m['tag']}={m['audio']}\")")
.venv-music/bin/python $F/scripts/swing_probe.py $2 $C/results/swing_takes.json $args > $C/logs/swing_takes.log 2>&1
tail -n 2 $C/logs/swing_takes.log
