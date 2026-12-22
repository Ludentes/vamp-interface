#!/usr/bin/env bash
# Covers for one song: K=2 and K=3 (noise-start), seeds 1-8, cs 1.0, acute lyrics, descriptive genre caption.
# Usage: covers.sh SONG GUIDE_FULL_JSON CAPTION   (ComfyUI on 8244, output dir exp_output/fundamentals_acceptance/audio)
cd /home/newub/w/vamp-interface
F=exp_output/fundamentals_acceptance; song=$1 guide=$2 cap=$3
export COVER_ARCH=$F/$song/cover COVER_AUDIO=$PWD/$F/audio
mkdir -p $COVER_ARCH/takes $COVER_ARCH/logs $COVER_ARCH/aas
for K in 2 3; do
  python3 $F/scripts/run_cover.py --guide $guide --lyrics $F/lyrics/umka_$song.ru.txt --lang ru --lyric-mode acute \
    --caption $cap --strength 1.0 --noise-start $K --seeds 1-8 --cell cov_${song}_k$K
done
