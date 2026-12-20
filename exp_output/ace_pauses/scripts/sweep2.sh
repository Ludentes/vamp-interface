#!/usr/bin/env bash
# Round 2: more seeds (109-116) at 80 and 90 s; structure lever: no [chorus] tag (one lyric block) at 80 s, seeds 101-108.
set -euo pipefail
cd "$(dirname "$0")/../../.."
for d in 80 90; do
  python3 exp_output/ace_aas/scripts/run_generation.py --server 127.0.0.1:8199 --seeds 109-116 --sets umka \
    --langs en,ru --seconds $d --lyrics-file 'data/song_spec/lyrics/umka.v2.{lang}.txt' --out exp_output/ace_pauses --suffix _v2_d$d
done
python3 exp_output/ace_aas/scripts/run_generation.py --server 127.0.0.1:8199 --seeds 101-108 --sets umka \
  --langs en,ru --seconds 80 --lyrics-file 'exp_output/ace_pauses/lyrics/umka.v2.notag.{lang}.txt' --out exp_output/ace_pauses --suffix _v2notag_d80
