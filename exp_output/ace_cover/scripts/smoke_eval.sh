#!/usr/bin/env bash
# Smoke check (not the sweep metric): separate the vocals of the given takes, then pyin-vs-score probe.
# Usage: bash exp_output/ace_cover/scripts/smoke_eval.sh en|ru TAKE.flac [TAKE.flac ...]   (run from the repo root)
set -euo pipefail
L=$1; shift
A=exp_output/ace_cover
bash scripts/music_eval/uvrun.sh python $A/scripts/separate_ref.py "$@" $A/audio/sep >> $A/logs/sep_smoke.log 2>&1
B=$A/guides/build_${L}_t$([ "$L" = ru ] && echo 12 || echo 8)
V=(); for f in "$@"; do V+=("$A/audio/sep/$(basename "${f%.*}")_vocals.flac"); done
cd $A && ../music_symbolic/probes/uvrun.sh python scripts/probe_melody_smoke.py ${B#$A/}/midi/vocal_plain.mid "${V[@]#$A/}" 2>&1 | grep -v Warn | tee -a logs/smoke_melody_sep.txt
