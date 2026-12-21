#!/usr/bin/env bash
# RU main song on the G4 guide (v3_ru_s1_t67), noised-guide start K=2, 8 seeds; the RU production settings.
set -uo pipefail
cd /home/newub/w/vamp-interface
A=exp_output/ace_ru_g4
python3 $A/scripts/run_cover.py --guide $A/guides/v3_ru_s1_t67_full.json --lyrics data/song_spec/lyrics/umka.v3.ru.txt \
  --lang ru --lyric-mode acute --caption capA_dry --strength 1.0 --noise-start 2 --seeds 1-8
