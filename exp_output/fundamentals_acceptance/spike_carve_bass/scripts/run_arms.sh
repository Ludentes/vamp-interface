#!/usr/bin/env bash
# Usage: run_arms.sh CELL GUIDE_JSON CAPTION SEEDS [LYRICS]  (K=3, cs 1.0, acute; default lyrics = data/song_spec file, control passes the scratch copy)
cd /home/newub/w/vamp-interface
F=exp_output/fundamentals_acceptance; SP=$F/spike_carve_bass
export COVER_ARCH=$PWD/$SP COVER_AUDIO=$PWD/$SP/audio
LY=${5:-data/song_spec/lyrics/umka_jazz.ru.txt}
mkdir -p $SP/audio/cover
python3 $F/spike_jazz_words/scripts/run_cover_spike.py --guide $2 --lyrics $LY --lang ru --lyric-mode acute \
  --caption $3 --strength 1.0 --noise-start 3 --seeds $4 --cell $1 >> $SP/logs/covers.log 2>&1
mv /home/newub/w/ComfyUI/output/cover/${1}_s*_00001.flac $SP/audio/cover/ 2>/dev/null
