#!/usr/bin/env bash
# EN round 3 (extra, outside the brief's cell list): K=2 on the G4 guide (v3_en_c1f_t67, the final_v3 main EN pick's
# guide), main song, seeds 1-4. Question: does the noised start keep the opening lines the G4 guide lost, while the
# G4 register keeps ringing under 12 dB? Plain lyrics, capA_dry, cs 1.0.
set -uo pipefail
cd /home/newub/w/vamp-interface
A=exp_output/ace_en_cover; O=$A/guides; R="python3 $A/scripts/run_cover.py"; L=data/song_spec/lyrics
$R --guide $O/v3_en_c1f_t67_full.json --lyrics $L/umka.v3.en.txt --lang en --lyric-mode plain --caption capA_dry --strength 1.0 --noise-start 2 --seeds 1-4
