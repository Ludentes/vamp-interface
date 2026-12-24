#!/usr/bin/env bash
# Covers on this computer (ComfyUI on 127.0.0.1:8244) and scores: K=3, cs 1.0, English, plain lyrics, 8 seeds (docs/guides/ace-cover-production-recipe.md).
# Usage: covers_local.sh LYRICS CELL:GUIDE [CELL:GUIDE ...]   GUIDE = guides/<GUIDE>_full.json
cd /home/newub/w/vamp-interface; R=exp_output/pipeline_runs/2026-12-23-jazz-en; F=exp_output/fundamentals_acceptance
export COVER_ARCH=$PWD/$R COVER_AUDIO=$PWD/$R/audio; mkdir -p $R/audio/cover $R/results/harness; ly=$1; shift
for a in "$@"; do python3 $F/scripts/run_cover.py --server 127.0.0.1:8244 --guide $R/guides/${a#*:}_full.json --lyrics $ly --lang en --lyric-mode plain --caption jazz_swing --strength 1.0 --noise-start 3 --seeds 1-8 --cell ${a%%:*}; done
for a in "$@"; do python3 $F/scripts/score.py "${a%%:*}_s*"; done
