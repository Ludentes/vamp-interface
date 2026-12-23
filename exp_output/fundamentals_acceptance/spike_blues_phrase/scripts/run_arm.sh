#!/usr/bin/env bash
# Usage: run_arm.sh CELL GUIDE_JSON SEEDS  (local ComfyUI 127.0.0.1:8244, K=3, cs 1.0, acute, blues_shuffle, umka_blues lyrics);
# adapted from spike_blues_tempo/scripts/run_arm.sh
cd /home/newub/w/vamp-interface
F=exp_output/fundamentals_acceptance; SP=$F/spike_blues_phrase
export COVER_ARCH=$PWD/$SP COVER_AUDIO=$PWD/$SP/audio
mkdir -p $SP/audio/cover
.venv-music/bin/python $F/scripts/run_cover.py --server 127.0.0.1:8244 --guide $2 --lyrics data/song_spec/lyrics/umka_blues.ru.txt --lang ru \
  --lyric-mode acute --caption blues_shuffle --strength 1.0 --noise-start 3 --seeds $3 --cell $1 >> $SP/logs/covers.log 2>&1
