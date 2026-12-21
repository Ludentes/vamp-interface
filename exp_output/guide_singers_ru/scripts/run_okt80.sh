#!/usr/bin/env bash
# Oktyabrina pexp 80 (between the passing 60 and the failing 100), after the base arms finish.
cd /home/newub/w/vamp-interface; G=exp_output/guide_singers_ru
while pgrep -f run_base_arms.sh >/dev/null; do sleep 20; done
bash $G/scripts/build_arm.sh v3b_ru_c1f okt_pexp80 $G/scripts/cfg_okt_pexp80.json
