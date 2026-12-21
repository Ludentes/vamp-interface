#!/usr/bin/env bash
# Full-song round 2: upstream cover_noise_strength (start from the noised guide latent at step K of 8), main RU
# song, E4 guide, cs 1.0, acute, capA_dry, seeds 1-4, K = 1, 2, 3; then the alt song at the best K is added by hand.
set -uo pipefail
cd /home/newub/w/vamp-interface
A=exp_output/ace_ru_cover; O=$A/guides; R="python3 $A/scripts/run_cover.py"; L=data/song_spec/lyrics
for k in 1 2 3; do
  $R --guide $O/v3_ru_s1_full.json --lyrics $L/umka.v3.ru.txt --lang ru --lyric-mode acute --noise-start $k --seeds 1-4
done
