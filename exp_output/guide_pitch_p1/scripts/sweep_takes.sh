#!/usr/bin/env bash
# ACE takes for the passing arms: production cell K=2 (noise-start 2, cs 1.0, capA_dry), EN plain / RU acute, seeds 1-4.
# Usage: sweep_takes.sh ARM [ARM ...]
cd /home/newub/w/vamp-interface
G=exp_output/guide_pitch_p1
for arm in "$@"; do
  python3 $G/scripts/run_cover.py --guide $G/guides/v3b_en_r1f_${arm}_full.json --lyrics data/song_spec/lyrics/umka.v3b.en.txt \
    --lang en --lyric-mode plain --caption capA_dry --strength 1.0 --noise-start 2 --seeds 1-4
  python3 $G/scripts/run_cover.py --guide $G/guides/v3b_ru_c1f_${arm}_full.json --lyrics data/song_spec/lyrics/umka.v3b.ru.txt \
    --lang ru --lyric-mode acute --caption capA_dry --strength 1.0 --noise-start 2 --seeds 1-4
done
