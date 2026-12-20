#!/usr/bin/env bash
# Grow the best plain cell per song (most quality-gate-near takes, median recall; results/cells.md round 1) to 16 seeds.
set -uo pipefail
cd /home/newub/w/vamp-interface
R="python3 exp_output/final_v3/scripts/run_ace.py plain"
$R --song v3_en --caption dry_low --seeds 109-116
$R --song v3_ru --caption capA_dry --seeds 109-116
$R --song v3b_en --caption dry_low --seeds 109-116
$R --song v3b_ru --caption capA_dry --seeds 109-116
