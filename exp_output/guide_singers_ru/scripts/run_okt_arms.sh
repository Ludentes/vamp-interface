#!/usr/bin/env bash
# Oktyabrina arms on the pexp 60 pitch line (shared sample): A = + vibrato; B = A + curve offsets
# (tension -20 -> -1 unit; voicing 85 -> -1.8 dB, a little more aspiration).
cd /home/newub/w/vamp-interface; G=exp_output/guide_singers_ru
while pgrep -f run_chi_arms.sh >/dev/null; do sleep 20; done
bash $G/scripts/build_rerender_arm.sh v3b_ru_c1f okt_pexp60 okt_pexp60vib 1
bash $G/scripts/build_rerender_arm.sh v3b_ru_c1f okt_pexp60 okt_pexp60vib_var 1 '{"tenc": -20, "voic": 85}'
