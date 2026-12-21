#!/usr/bin/env bash
# Note-level melody check (probes/take_note_hits.py, copied from guide_pitch_p1) on every take matching GLOB,
# against the take's own guide score MIDI. Usage: note_hits.sh GLOB OUT_NAME
cd /home/newub/w/vamp-interface
A=exp_output/electro_swing/acceptance
args=$(python3 -c "
import json,glob,sys
for f in sorted(glob.glob('$A/takes/$1.json')):
    m=json.load(open(f)); print(f\"{m['tag']}={m['audio']}={m['score_midi']}\")")
systemd-run --user --scope -p MemoryMax=24G bash scripts/music_eval/uvrun.sh python -I $A/probes/take_note_hits.py \
  $A/results/$2.json $args 2>&1 | grep -v '^ *[0-9]*%\|Downloading\|Installed\|it/s'
