#!/usr/bin/env bash
# Usage: run_arm.sh CELL GUIDE_JSON CAPTION SEEDS   (shard, K=3, cs 1.0, acute, original blues lyrics); adapted from spike_blues_words
cd /home/newub/w/vamp-interface
F=exp_output/fundamentals_acceptance; SP=$F/spike_blues_tempo
export COVER_ARCH=$PWD/$SP COVER_AUDIO=$PWD/$SP/audio
mkdir -p $SP/audio/cover
python3 $SP/scripts/run_remote_spike.py --server 192.168.87.25:8188 --guide $2 --lyrics $F/lyrics/umka_blues.ru.txt --lang ru \
  --lyric-mode acute --caption $3 --strength 1.0 --noise-start 3 --seeds $4 --cell $1 >> $SP/logs/covers.log 2>&1
