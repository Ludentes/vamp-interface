#!/usr/bin/env bash
# Round 1 guides: pexp 100 and pexp 60 for both builds, two builds at a time (CPU).
cd /home/newub/w/vamp-interface/exp_output/guide_pitch_p1
for arm in pexp100 pexp60; do
  bash scripts/build_arm.sh v3b_en_r1f $arm $PWD/scripts/cfg_$arm.json &
  bash scripts/build_arm.sh v3b_ru_c1f $arm $PWD/scripts/cfg_$arm.json &
  wait
done
echo round1 done
