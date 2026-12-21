#!/usr/bin/env bash
# ACE takes for the RU arms that go to ACE: production cell K=2 (noise-start 2, cs 1.0, capA_dry), acute lyrics, seeds 1-4.
# Usage: sweep_takes.sh ARM [ARM ...]      (ComfyUI on port 8242)
cd /home/newub/w/vamp-interface
G=exp_output/guide_pitch_ru
for arm in "$@"; do
  python3 $G/scripts/run_cover.py --guide $G/guides/v3b_ru_c1f_${arm}_full.json --lyrics data/song_spec/lyrics/umka.v3b.ru.txt \
    --lang ru --lyric-mode acute --caption capA_dry --strength 1.0 --noise-start 2 --seeds 1-4
done
