#!/usr/bin/env bash
# EN round 2 (K=2 left ringing over the 12 dB gate on the main song): K=1 and K=3, main EN song, seeds 1-4, on both
# E4 guides (steady and piano). Plain lyrics, capA_dry, cs 1.0.
set -uo pipefail
cd /home/newub/w/vamp-interface
A=exp_output/ace_en_cover; O=$A/guides; R="python3 $A/scripts/run_cover.py"; L=data/song_spec/lyrics
for k in 1 3; do
  for g in v3_en_c1_full v3_en_c1_acc-build; do
    $R --guide $O/$g.json --lyrics $L/umka.v3.en.txt --lang en --lyric-mode plain --caption capA_dry --strength 1.0 --noise-start $k --seeds 1-4
  done
done
