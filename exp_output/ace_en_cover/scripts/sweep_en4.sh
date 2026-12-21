#!/usr/bin/env bash
# EN round 4 (extra): G4 guide + K=2 passed every validated gate on 4 main-song seeds, so: main song seeds 5-8, and the
# alt song on its G4 guide (v3b_en_r1f_t67), seeds 1-8. Plain lyrics, capA_dry, cs 1.0.
set -uo pipefail
cd /home/newub/w/vamp-interface
A=exp_output/ace_en_cover; O=$A/guides; R="python3 $A/scripts/run_cover.py"; L=data/song_spec/lyrics
$R --guide $O/v3_en_c1f_t67_full.json --lyrics $L/umka.v3.en.txt --lang en --lyric-mode plain --caption capA_dry --strength 1.0 --noise-start 2 --seeds 5-8
$R --guide $O/v3b_en_r1f_t67_full.json --lyrics $L/umka.v3b.en.txt --lang en --lyric-mode plain --caption capA_dry --strength 1.0 --noise-start 2 --seeds 1-8
