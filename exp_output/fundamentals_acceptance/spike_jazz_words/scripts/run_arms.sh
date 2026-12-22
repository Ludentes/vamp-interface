#!/usr/bin/env bash
# Spike driver. Usage: run_arms.sh CELL GUIDE_JSON CAPTION SEEDS   (K=3, cs 1.0, acute, same lyrics as the baseline)
cd /home/newub/w/vamp-interface
F=exp_output/fundamentals_acceptance; SP=$F/spike_jazz_words
export COVER_ARCH=$PWD/$SP COVER_AUDIO=$PWD/$SP/audio
mkdir -p $SP/audio
python3 $SP/scripts/run_cover_spike.py --guide $2 --lyrics $F/lyrics/umka_jazz.ru.txt --lang ru --lyric-mode acute \
  --caption $3 --strength 1.0 --noise-start 3 --seeds $4 --cell $1 >> $SP/logs/covers.log 2>&1
mv /home/newub/w/ComfyUI/output/cover/${1}_s*_00001.flac $SP/audio/cover/ 2>/dev/null
