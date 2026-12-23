#!/bin/bash
# Build, compile and check both versions; every output lands in checks/. Run from anywhere.
D=exp_output/fundamentals_acceptance/jazz_rewrite; cd "$(dirname "$0")/../../.." || exit 1; mkdir -p $D/checks; PY=.venv-music/bin/python
for V in "" square; do N=jazz_ru_v6${V:+_$V}; C=$D/checks/$N; echo "== $N"
$PY -m exp_output.fundamentals_acceptance.jazz_rewrite.build_song_v6 $V 2>&1 | tee $C.staged_validators.txt
$PY -m scripts.music_spec.compose $D/$N.lead
$PY -m scripts.music_spec.score_spec $D/$N.abc --out $C.score_spec.json 2>&1 | tee $C.score_spec.txt
$PY -m scripts.music_spec.phrase_check $D/$N.abc --out $C.phrase_check.json 2>&1 | tee $C.phrase_check.txt
$PY $D/check_rules.py $D/$N.abc > $C.durations.txt 2>&1; tail -9 $C.durations.txt
$PY -m scripts.music_symbolic.build $D/$N.abc --out $D/build/$N --to score --tessitura 67 > $C.score_stage.txt 2>&1; echo "score stage rc $?"
done
