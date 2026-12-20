#!/usr/bin/env bash
# Round 2 cover cells on the G4-median (t67) guides: caption {capA_dry, dry} x strength {1.0, 0.85}, seeds 1-4.
# Usage: sweep_t67.sh SONG GUIDE_NAME [SEEDS]
set -uo pipefail
cd /home/newub/w/vamp-interface
song=$1 guide=$2 seeds=${3:-1-4}
lm=plain; [[ $song == *_ru ]] && lm=acute
for cap in capA_dry dry; do for cs in 1.0 0.85; do
  python3 exp_output/final_v3/scripts/run_ace.py cover --song $song --guide exp_output/final_v3/guides/$guide.json \
    --strength $cs --caption $cap --lyric-mode $lm --seeds $seeds
done; done
