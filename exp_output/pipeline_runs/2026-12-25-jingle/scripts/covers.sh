#!/usr/bin/env bash
# Eight covers of a jingle guide on this computer, then the bench. Settings: docs/guides/ace-cover-production-recipe.md.
# Usage: covers.sh CELL LYRICS_NAME GUIDE_NAME
set -euo pipefail
cd /home/newub/w/vamp-interface; R=exp_output/pipeline_runs/2026-12-25-jingle; S=exp_output/fundamentals_acceptance/scripts
export COVER_ARCH=$PWD/$R COVER_AUDIO=$PWD/$R/audio
systemd-run --user --unit=ace-jingle -p MemoryMax=32G --working-directory=/home/newub/w/ComfyUI /home/newub/w/ComfyUI/.venv/bin/python main.py --listen 127.0.0.1 --port 8244 --cache-none --output-directory $PWD/$R/audio --disable-auto-launch
trap 'systemctl --user stop ace-jingle' EXIT
for i in $(seq 60); do curl -s -m 2 127.0.0.1:8244/system_stats >/dev/null && break; sleep 1; done
python3 $S/run_cover.py --server 127.0.0.1:8244 --guide $R/guides/$3_full.json --lyrics $R/lyrics/$2.txt --lang ru --lyric-mode acute --caption jazz_swing --strength 1.0 --noise-start 3 --jitter off --seeds 1-8 --cell $1
systemctl --user stop ace-jingle; trap - EXIT
# two halves side by side, each with its own folder, then joined
for h in 1-4 5-8; do python3 $S/score.py "$1_s[$h]" --out $COVER_ARCH/results/half_$1_$h & done; wait
cp $R/results/half_$1_*/$1_s* $R/results/harness/
