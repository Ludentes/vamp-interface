#!/usr/bin/env bash
# One-off: CHiAKi against a fresh Awata control, blues then English jazz, on this computer (unit ace-chi). Scoring of the blues
# runs while the English covers are made. The engine writes into one output folder, so it is restarted between the songs.
cd /home/newub/w/vamp-interface; P=exp_output/pipeline_runs
up(){ for i in $(seq 60); do curl -s -m 2 http://127.0.0.1:8244/system_stats >/dev/null && return; sleep 2; done; exit 1; }
gen(){ sed '/score.py/d' $P/$1/scripts/covers_local.sh > /tmp/claude-1000/s/252943243175/scratchpad/gen_$1.sh; bash /tmp/claude-1000/s/252943243175/scratchpad/gen_$1.sh "${@:2}"; }
BL="$P/2026-12-23-blues/lyrics/umka_blues_v3.ru.txt b3L:blues_ru_v3_hard_f_acc-texture b3chA:blues_ru_v3_hard_chiA_f_acc-texture b3chB:blues_ru_v3_hard_chiB_f_acc-texture"
EL="$P/2026-12-23-jazz-en/lyrics/umka_jazz_en_v2.en.txt en2L:jazz_en_v2_d_acc-texture en2chA:jazz_en_v2_chiA_d_acc-texture en2chB:jazz_en_v2_chiB_d_acc-texture"
up; gen 2026-12-23-blues $BL || exit 1; echo "blues made $(date +%T)"
bash $P/2026-12-23-blues/scripts/covers_local.sh $BL & s=$!
systemctl --user stop ace-chi; systemctl --user reset-failed ace-chi 2>/dev/null
(cd /home/newub/w/ComfyUI && systemd-run --user --unit=ace-chi -p MemoryMax=32G --working-directory=/home/newub/w/ComfyUI .venv/bin/python main.py --listen 127.0.0.1 --port 8244 --cache-none --output-directory $OLDPWD/$P/2026-12-23-jazz-en/audio --disable-auto-launch)
up; gen 2026-12-23-jazz-en $EL || exit 1; echo "English made $(date +%T)"; systemctl --user stop ace-chi
wait $s; echo "blues scored $(date +%T)"; bash $P/2026-12-23-jazz-en/scripts/covers_local.sh $EL; echo "English scored $(date +%T)"
