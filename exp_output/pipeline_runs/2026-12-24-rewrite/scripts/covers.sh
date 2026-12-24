#!/usr/bin/env bash
# Covers of the rewrite test on this computer (ComfyUI on 127.0.0.1:8244, output folder = this run's audio/). Settings from
# docs/guides/ace-cover-production-recipe.md: K=3, cs 1.0, jitter off, 8 seeds; RU acute + blues_shuffle, EN plain + jazz_swing.
# Usage: covers.sh make|score ru|en CELL LYRICS_NAME GUIDE_NAME
cd /home/newub/w/vamp-interface; R=exp_output/pipeline_runs/2026-12-24-rewrite; S=exp_output/fundamentals_acceptance/scripts
export COVER_ARCH=$PWD/$R COVER_AUDIO=$PWD/$R/audio
if [ $2 = ru ]; then P=exp_output/pipeline_runs/2026-12-23-blues; o="--lang ru --lyric-mode acute --caption blues_shuffle"; else P=exp_output/pipeline_runs/2026-12-23-jazz-en; o="--lang en --lyric-mode plain --caption jazz_swing"; fi
[ $1 = make ] && exec python3 $S/run_cover.py --server 127.0.0.1:8244 --guide $P/guides/$5_full.json --lyrics $P/lyrics/$4.txt $o --strength 1.0 --noise-start 3 --jitter off --seeds 1-8 --cell $3
exec python3 $S/score.py "$3_s*"
