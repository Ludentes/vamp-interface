#!/usr/bin/env bash
# Build the draft and run every check on it.
cd /home/newub/w/vamp-interface; D=exp_output/pipeline_runs/2026-12-25-jingle; PY=.venv-music/bin/python; N=jingle_${1:-v2}
$PY $D/scripts/build_song.py ${1:-v2} && $PY -m scripts.music_spec.compose $D/drafts/$N.lead
$PY -m scripts.music_spec.score_spec $D/drafts/$N.abc --out $D/results/$N.score_spec.json
$PY -m scripts.music_spec.phrase_check $D/drafts/$N.abc --out $D/results/$N.phrase_check.json
$PY exp_output/fundamentals_acceptance/jazz_rewrite/check_rules.py $D/drafts/$N.abc
