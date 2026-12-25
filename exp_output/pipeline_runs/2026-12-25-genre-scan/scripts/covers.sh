#!/usr/bin/env bash
# Scan covers. Settings: docs/guides/ace-cover-production-recipe.md (K=3, cs 1.0, jitter off, acute). Usage: covers.sh SEEDS ARMS...   arms: v h p(=no guide, seed 1-2)
set -euo pipefail
cd /home/newub/w/vamp-interface; R=exp_output/pipeline_runs/2026-12-25-genre-scan; seeds=$1; shift
export COVER_ARCH=$PWD/$R COVER_AUDIO=$PWD/$R/audio
systemd-run --user --unit=ace-scan -p MemoryMax=32G --working-directory=/home/newub/w/ComfyUI /home/newub/w/ComfyUI/.venv/bin/python main.py --listen 127.0.0.1 --port 8244 --cache-none --output-directory $PWD/$R/audio --disable-auto-launch
trap 'systemctl --user stop ace-scan' EXIT
for i in $(seq 60); do curl -s -m 2 127.0.0.1:8244/system_stats >/dev/null && break; sleep 1; done
for arm in "$@"; do for c in pop disco bossa funk reggae rock; do
  case $arm in v) G=scan_v_acc-none_full X="--noise-start 3 --strength 1.0";; h) G=scan_h_full X="--noise-start 3 --strength 1.0";; p) G=scan_h_full X="--plain --no-aas";; esac
  python3 $R/scripts/cover.py --server 127.0.0.1:8244 --guide $R/guides/$G.json --lyrics $R/lyrics/scan.ru.txt --lang ru --lyric-mode acute --caption $c --jitter off $X --seeds $([ $arm = p ] && echo ${PSEEDS:-1-2} || echo $seeds) --cell ${arm}_$c
done; done
