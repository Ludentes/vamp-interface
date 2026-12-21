#!/usr/bin/env bash
# EN round 1: noised-guide start K=2 (run_cover.py --noise-start 2), both EN songs, E4 guides: the steady synthetic
# accompaniment (final_v3 guide copied as *_full) and the build's piano (render_guides.py --acc build).
# Plain lyrics, capA_dry, cs 1.0, seeds 1-8.
set -uo pipefail
cd /home/newub/w/vamp-interface
A=exp_output/ace_en_cover; O=$A/guides; R="python3 $A/scripts/run_cover.py"; L=data/song_spec/lyrics
for g in v3_en_c1_full v3_en_c1_acc-build; do
  $R --guide $O/$g.json --lyrics $L/umka.v3.en.txt --lang en --lyric-mode plain --caption capA_dry --strength 1.0 --noise-start 2 --seeds 1-8
done
for g in v3b_en_r1f_full v3b_en_r1f_acc-build; do
  $R --guide $O/$g.json --lyrics $L/umka.v3b.en.txt --lang en --lyric-mode plain --caption capA_dry --strength 1.0 --noise-start 2 --seeds 1-8
done
