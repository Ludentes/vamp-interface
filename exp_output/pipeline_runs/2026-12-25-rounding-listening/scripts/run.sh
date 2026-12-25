#!/usr/bin/env bash
set -euo pipefail
R=$(cd "$(dirname "$0")/.." && pwd); C=/home/newub/w/ComfyUI; u=ace-rounding-switch
systemd-run --user --unit=$u -p MemoryMax=32G --working-directory=$C $C/.venv/bin/python main.py --listen 127.0.0.1 --port 8245 --output-directory $R/audio --disable-auto-launch 2>/dev/null
trap "journalctl --user -u $u --no-pager -o cat > $R/logs/server.log; systemctl --user stop $u" EXIT
for i in $(seq 120); do curl -s -m 2 127.0.0.1:8245/system_stats >/dev/null && break; sleep 0.5; done
python3 $R/scripts/takes.py 8245
