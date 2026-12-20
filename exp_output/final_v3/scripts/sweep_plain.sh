#!/usr/bin/env bash
# Plain ACE baseline (no guide) on the v3 / v3b lyrics: auto duration (ace_common.duration_rule), captions from
# the ace_pauses follow-up (capA_dry = energetic solo piano + dry vocal; dry_low = base caption, dry vocal, low alto),
# 8 seeds each; then one drums option cell (capB_dry) with 4 seeds. Grown later where promising.
set -uo pipefail
cd /home/newub/w/vamp-interface
R="python3 exp_output/final_v3/scripts/run_ace.py plain"
for song in v3_en v3_ru v3b_en v3b_ru; do
  $R --song $song --caption capA_dry --seeds 101-108
  $R --song $song --caption dry_low --seeds 101-108
done
for song in v3_en v3_ru v3b_en v3b_ru; do
  $R --song $song --caption capB_dry --seeds 101-104
done
