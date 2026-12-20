#!/usr/bin/env bash
# Score every render not yet scored: Whisper + gaps + AAS, Demucs vocal activity, slow-start, reverb-over-time, tables.
set -euo pipefail
cd "$(dirname "$0")/../../.."
S=exp_output/ace_pauses/scripts
python3 $S/score_all.py manifest
WHISPER_DEVICE=cuda $S/uvrun.sh python -I $S/score.py --batch exp_output/ace_pauses/logs/manifest_all.jsonl >> exp_output/ace_pauses/logs/score_all.out 2>&1
$S/uvrun_sep.sh python -I $S/vocal_activity.py exp_output/ace_pauses/results/score >> exp_output/ace_pauses/logs/vocal_activity.out 2>&1
python3 $S/score_all.py table > /dev/null
$S/uvrun.sh python -I $S/slow_start.py > /dev/null 2>&1
$S/uvrun.sh python -I $S/reverb_time.py "$@" > /dev/null 2>&1
