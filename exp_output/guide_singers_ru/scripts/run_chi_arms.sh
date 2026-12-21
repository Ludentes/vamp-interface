#!/usr/bin/env bash
# CHiAKi arms on the pexp 60 pitch line (one pitch-model sample, shared): A = + vibrato; B = A + curve offsets
# (tension -20 -> -1 unit, the production CHiAKi default before Awata; breathiness +25 -> +3 dB).
cd /home/newub/w/vamp-interface; G=exp_output/guide_singers_ru
while pgrep -f run_okt80.sh >/dev/null; do sleep 20; done
bash $G/scripts/build_rerender_arm.sh v3b_ru_c1f chi_pexp60 chi_pexp60vib 1
bash $G/scripts/build_rerender_arm.sh v3b_ru_c1f chi_pexp60 chi_pexp60vib_var 1 '{"tenc": -20, "brec": 25}'
