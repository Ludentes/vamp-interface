#!/usr/bin/env bash
# Round 3: best-of-16 at the rule's duration (--seconds auto = 72 s for the 8-line umka v2 lyrics), seeds 109-116.
set -euo pipefail
cd "$(dirname "$0")/../../.."
python3 exp_output/ace_aas/scripts/run_generation.py --server 127.0.0.1:8199 --seeds 109-116 --sets umka \
  --langs en,ru --seconds auto --lyrics-file 'data/song_spec/lyrics/umka.v2.{lang}.txt' --out exp_output/ace_pauses --suffix _v2_d72
