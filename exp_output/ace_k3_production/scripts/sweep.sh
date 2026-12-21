#!/usr/bin/env bash
# K=2 vs K=3 production covers, seeds 1-8. Reused takes (arms.REUSE) are not re-made: RU K=2/K=3 and EN K=2 run seeds
# 5-8 only, EN K=3 seeds 1-8. Production cell: cs 1.0, capA_dry. ComfyUI on port 8246.
set -euo pipefail
cd /home/newub/w/vamp-interface
D="python3 exp_output/ace_k3_production/scripts/run_cover.py --caption capA_dry --strength 1.0"
RU="$D --guide exp_output/guide_pitch_ru/guides/v3b_ru_c1f_pexp60fixvib_full.json --lyrics data/song_spec/lyrics/umka.v3b.ru.txt --lang ru --lyric-mode acute"
EN="$D --guide exp_output/guide_pitch_p1/guides/v3b_en_r1f_pexp100vib_full.json --lyrics data/song_spec/lyrics/umka.v3b.en.txt --lang en --lyric-mode plain"
$EN --noise-start 3 --seeds 1-8 --cell EN_K3
$EN --noise-start 2 --seeds 5-8 --cell EN_K2
$RU --noise-start 2 --seeds 5-8 --cell RU_K2
$RU --noise-start 3 --seeds 5-8 --cell RU_K3
