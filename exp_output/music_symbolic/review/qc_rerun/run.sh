#!/usr/bin/env bash
# Re-run QC only (no audio rebuild) on the v2 masters with the fixed click gate (fixes-v2-defaults.md).
set -uo pipefail
REPO=/home/newub/w/vamp-interface; cd "$REPO"
export CUDA_VISIBLE_DEVICES=""
for d in ru_s5 en_s5 ru_S3 en_S2 ru_s5_awata en_s5_awata; do
  draft=$(python3 -c "import json;print(json.load(open('exp_output/music_symbolic/$d/logs/score.json'))['draft'])")
  bash exp_output/music_symbolic/probes/uvrun.sh python -m scripts.music_symbolic.build "$draft" \
    --out "exp_output/music_symbolic/$d" --from qc --to qc \
    > "exp_output/music_symbolic/review/qc_rerun/$d.log" 2>&1
  echo "$d exit=$?"
done
