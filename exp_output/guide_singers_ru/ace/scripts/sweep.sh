#!/usr/bin/env bash
# ACE covers for the Oktyabrina guides: production cell (cs 1.0, capA_dry, acute RU lyrics) at K=2 and K=3, seeds 1-4.
# Awata pexp60fixvib takes are reused (probes/workflow_check.py): K=2 = guide_pitch_ru, K=3 = spike_no_voice A0K3.
# ComfyUI on port 8245.
set -euo pipefail
cd /home/newub/w/vamp-interface
G=exp_output/guide_singers_ru
C="python3 $G/ace/scripts/run_cover.py --lyrics data/song_spec/lyrics/umka.v3b.ru.txt --lang ru --lyric-mode acute --caption capA_dry --strength 1.0 --seeds 1-4"
$C --guide $G/guides/v3b_ru_c1f_okt_pexp60vib_var_full.json --noise-start 2 --cell OKB_K2
$C --guide $G/guides/v3b_ru_c1f_okt_pexp60vib_var_full.json --noise-start 3 --cell OKB_K3
$C --guide $G/guides/v3b_ru_c1f_okt_pexp60vib_full.json --noise-start 2 --cell OKA_K2
$C --guide $G/guides/v3b_ru_c1f_okt_pexp60vib_full.json --noise-start 3 --cell OKA_K3
