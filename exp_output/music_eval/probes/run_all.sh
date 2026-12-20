#!/usr/bin/env bash
# Reproduce every harness run of the validation and baseline (2026-12-20). ~1 h on the 5090 with a warm cache.
set -u
cd "$(dirname "$0")/../../.."
RUN="systemd-run --user --scope -q -p MemoryMax=24G bash scripts/music_eval/uvrun.sh"
P=exp_output/music_eval/probes; R=exp_output/music_eval/results
[ -f $P/degradations.csv ] || $RUN python $P/make_degradations.py
$RUN python -m scripts.music_eval.evaluate --batch $P/degradations.csv --out-dir $R/validation --refresh > $R/validation_refresh.log 2>&1
$RUN python -m scripts.music_eval.evaluate --batch $P/baseline.csv --out-dir $R/baseline > $R/baseline.log 2>&1
$RUN python -m scripts.music_eval.evaluate --batch $P/rated_packs.csv --out-dir $R/rated_packs > $R/rated_packs.log 2>&1
$RUN python -m scripts.music_eval.evaluate --batch $P/ace_seeds.csv --out-dir $R/ace_seeds > $R/ace_seeds.log 2>&1
$RUN python $P/sep_fidelity.py > $R/sep_fidelity.log 2>&1
$RUN python $P/analyse_validation.py > $R/validation_tables.md 2> $R/analyse.log
echo all done
