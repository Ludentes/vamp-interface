#!/usr/bin/env bash
# One ComfyUI with one rounding. arm.sh base|clip PORT
set -euo pipefail
R=$(cd "$(dirname "$0")/.." && pwd); C=/home/newub/w/ComfyUI; r=$1 p=$2; u=ace-rounding-$r
systemd-run --user --unit=$u -p MemoryMax=32G --setenv=ACE_ROUNDING=$r --working-directory=$C $C/.venv/bin/python main.py --listen 127.0.0.1 --port $p --output-directory $R/audio --extra-model-paths-config $R/scripts/nodes.yaml --disable-auto-launch 2>/dev/null
trap "journalctl --user -u $u --no-pager -o cat > $R/logs/server_$r.log; systemctl --user stop $u" EXIT
for i in $(seq 120); do curl -s -m 2 127.0.0.1:$p/system_stats >/dev/null && break; sleep 0.5; done
python3 $R/scripts/client.py ours_$r $p
