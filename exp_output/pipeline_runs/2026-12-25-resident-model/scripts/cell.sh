#!/usr/bin/env bash
# One fresh ComfyUI per cell. Usage: cell.sh CELL "SERVER FLAGS" probe-arguments...
set -euo pipefail
cd /home/newub/w/vamp-interface; R=$PWD/exp_output/pipeline_runs/2026-12-25-resident-model; C=/home/newub/w/ComfyUI; cell=$1 flags=$2; shift 2; u=ace-spike-${cell//_/-}
curl -s -m 1 127.0.0.1:8244/system_stats >/dev/null && { echo "port 8244 is in use"; exit 1; }
mkdir -p $R/audio
systemd-run --user --unit=$u -p MemoryMax=32G --working-directory=$C $C/.venv/bin/python main.py --listen 127.0.0.1 --port 8244 $flags --output-directory $R/audio --disable-auto-launch 2>/dev/null
trap "journalctl --user -u $u --no-pager -o cat > $R/logs/server_$cell.log; systemctl --user stop $u" EXIT
for i in $(seq 90); do curl -s -m 2 127.0.0.1:8244/system_stats >/dev/null && break; sleep 0.5; done
python3 scripts/timed.py --log $R/logs/timings.jsonl --step $cell -- $C/.venv/bin/python $R/scripts/probe.py $cell $u "$@"
