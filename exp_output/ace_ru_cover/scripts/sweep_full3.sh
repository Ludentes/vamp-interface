#!/usr/bin/env bash
# Confirmation of the noised-guide start (K = 1, 2) on both RU songs, 8 seeds each (main: seeds 5-8 added).
set -uo pipefail
cd /home/newub/w/vamp-interface
A=exp_output/ace_ru_cover; O=$A/guides; R="python3 $A/scripts/run_cover.py"; L=data/song_spec/lyrics
for k in 1 2; do
  $R --guide $O/v3_ru_s1_full.json --lyrics $L/umka.v3.ru.txt --lang ru --lyric-mode acute --noise-start $k --seeds 1-8
  $R --guide $O/v3b_ru_c1f_full.json --lyrics $L/umka.v3b.ru.txt --lang ru --lyric-mode acute --noise-start $k --seeds 1-8
done
