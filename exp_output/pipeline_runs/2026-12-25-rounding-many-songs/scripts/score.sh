#!/usr/bin/env bash
# Four scorers side by side, without the taste models.
cd /home/newub/w/vamp-interface; R=exp_output/pipeline_runs/2026-12-25-rounding-many-songs
for i in 0 1 2 3; do systemd-run --user --scope -q -p MemoryMax=12G bash scripts/music_eval/uvrun.sh python -m scripts.music_eval.evaluate --batch $R/results/batch_$i.csv --no-aesthetics --out-dir $R/results/harness > $R/logs/score_$i.log 2>&1 & done; wait
ls $R/results/harness/*.json | wc -l
