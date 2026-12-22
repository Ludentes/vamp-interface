#!/usr/bin/env bash
# Usage: run_arms.sh CELL GUIDE_JSON START_GUIDE_JSON SEEDS   (K=3, cs 1.0, acute, jazz_swing caption, data/song_spec lyrics)
cd /home/newub/w/vamp-interface
F=exp_output/fundamentals_acceptance; SP=$F/spike_channel_split
export COVER_ARCH=$PWD/$SP COVER_AUDIO=$PWD/$SP/audio
mkdir -p $SP/audio/cover
.venv-music/bin/python $SP/scripts/run_cover_split.py --guide $2 --start-guide $3 --lyrics data/song_spec/lyrics/umka_jazz.ru.txt --lang ru --lyric-mode acute \
  --caption jazz_swing --strength 1.0 --noise-start 3 --seeds $4 --cell $1 >> $SP/logs/covers.log 2>&1
mv /home/newub/w/ComfyUI/output/cover/${1}_s*_00001.flac $SP/audio/cover/ 2>/dev/null
