#!/usr/bin/env bash
# Covers on the shard and scores: K=3, cs 1.0, acute, 8 seeds (docs/guides/ace-cover-production-recipe.md).
# Usage: covers.sh LYRICS CELL:GUIDE [CELL:GUIDE ...]   GUIDE = guides/<GUIDE>_full.json
cd /home/newub/w/vamp-interface; R=exp_output/pipeline_runs/2026-12-23-blues; F=exp_output/fundamentals_acceptance
export COVER_ARCH=$PWD/$R COVER_AUDIO=$PWD/$R/audio; mkdir -p $R/audio/cover $R/results/harness; ly=$1; shift
for a in "$@"; do python3 $F/scripts/run_cover_remote.py --server 192.168.87.25:8188 --guide $R/guides/${a#*:}_full.json --lyrics $ly --lang ru --lyric-mode acute --caption blues_shuffle --strength 1.0 --noise-start 3 --seeds 1-8 --cell ${a%%:*}; done
for a in "$@"; do python3 $F/scripts/score.py "${a%%:*}_s*"; done
