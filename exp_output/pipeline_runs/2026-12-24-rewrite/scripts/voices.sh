#!/usr/bin/env bash
# The new English words (v3b) with two other guide voices: CHiAKi softer (same pitch line as plain) and Awata (comparison only, not for sale).
set -euo pipefail
cd /home/newub/w/vamp-interface; N=exp_output/pipeline_runs/2026-12-24-rewrite; E=exp_output/pipeline_runs/2026-12-23-jazz-en
bash $E/scripts/build_voice.sh jazz_en_v3b_soft -3 "CHiAKi v1.8.1" exp_output/guide_singers_ru/scripts/cfg_chi_pexp60.json jazz_en_v3b '{"tenc": -20, "brec": 25}'
bash $E/scripts/build_voice.sh jazz_en_v3b_awata -3 "Awata Weak v3" exp_output/guide_pitch_p1/scripts/cfg_pexp100.json
systemd-run --user --unit=ace-voices -p MemoryMax=32G --working-directory=/home/newub/w/ComfyUI /home/newub/w/ComfyUI/.venv/bin/python main.py --listen 127.0.0.1 --port 8244 --cache-none --output-directory $PWD/$N/audio --disable-auto-launch
trap 'systemctl --user stop ace-voices' EXIT
for i in $(seq 60); do curl -s -m 2 127.0.0.1:8244/system_stats >/dev/null && break; sleep 2; done
for x in soft awata; do bash $N/scripts/covers.sh make en en_v3b_$x umka_jazz_en_v3b.en jazz_en_v3b_${x}_d_acc-texture; done
systemctl --user stop ace-voices; trap - EXIT
for x in soft awata; do bash $N/scripts/covers.sh score en en_v3b_$x; done
echo ALL_DONE
