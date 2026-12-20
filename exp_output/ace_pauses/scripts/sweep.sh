#!/usr/bin/env bash
# Duration sweep, v2 umka lyrics, EN+RU, seeds 101-108, all other settings as the 2026-12-20 ACE run.
# Needs the memory-capped ComfyUI on 127.0.0.1:8199 writing to exp_output/ace_pauses/audio.
set -euo pipefail
cd "$(dirname "$0")/../../.."
for d in ${DURS:-72 60 66 80 90 120}; do
  python3 exp_output/ace_aas/scripts/run_generation.py --server 127.0.0.1:8199 --seeds ${SEEDS:-101-108} --sets umka \
    --langs en,ru --seconds $d --lyrics-file 'data/song_spec/lyrics/umka.v2.{lang}.txt' \
    --out exp_output/ace_pauses --suffix _v2_d$d
done
