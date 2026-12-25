#!/usr/bin/env bash
# Rank every cell, counting holes only up to the end of the last sung note; the genre scan's quick tune gets the same treatment.
set -euo pipefail
cd /home/newub/w/vamp-interface; K=exp_output/pipeline_runs/2026-12-25-known-tunes; G=exp_output/pipeline_runs/2026-12-25-genre-scan
one(){ e=$(.venv-music/bin/python -c "
import json,sys,music21
m=json.load(open('$1/takes/$2_$3_s1.json')); st=music21.converter.parse(m['score_midi'])
print(round(max(d['endTimeSeconds'] for d in st.flatten().secondsMap if isinstance(d['element'], music21.note.Note)),2))")
  bash scripts/music_eval/uvrun.sh python -m scripts.music_eval.rank $1/results/harness "$2_$3_s*.json" --name "$5" --end $e > $K/results/rank_$4_$3.md; echo "$4 $3 end=$e"; }
for c in pop rock; do for n in korob ode auld; do one $K $n $c $n '' & done; one $G h $c quick 'умка,умку,умке,умкой' & done
for j in $(jobs -p); do wait $j; done
