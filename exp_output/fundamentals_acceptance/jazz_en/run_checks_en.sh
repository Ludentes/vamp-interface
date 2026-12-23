#!/bin/bash
# Compose and check one version of the English words, normal and square: the steps of ../jazz_rewrite/run_checks_v6.sh, plus
# the English word rules and the same-music proof. Outputs in checks/. Usage: run_checks_en.sh VERSION   (v1). Exit 0 = all pass,
# 3 = only the words need work (validators, durations, word rules; it can still be built), 1 = do not build.
D=exp_output/fundamentals_acceptance/jazz_en; cd "$(dirname "$0")/../../.." || exit 1; mkdir -p $D/checks; PY=.venv-music/bin/python
v=${1:?version, e.g. v1}; set -o pipefail; bad=""; step() { echo "   $1: $([ $2 = 0 ] && echo pass || echo FAIL)"; [ $2 = 0 ] || bad="$bad $N/$1"; }
for V in "" square; do N=jazz_en_$v${V:+_$V}; C=$D/checks/$N; echo "== $N"
$PY -m exp_output.fundamentals_acceptance.jazz_en.build_song_en $v $V 2>&1 | tee $C.staged_validators.txt; rc=$?; step staged_validators $rc; [ $rc -le 1 ] || exit 1
$PY -m scripts.music_spec.compose $D/$N.lead; rc=$?; step compose $rc; [ $rc = 0 ] || exit 1
$PY -m scripts.music_spec.score_spec $D/$N.abc --out $C.score_spec.json 2>&1 | tee $C.score_spec.txt; step score_spec $?
$PY -m scripts.music_spec.phrase_check $D/$N.abc --out $C.phrase_check.json 2>&1 | tee $C.phrase_check.txt; step phrase_check $?
$PY $D/../jazz_rewrite/check_rules.py $D/$N.abc > $C.durations.txt 2>&1; rc=$?; sed -n '/^bpm/,$p' $C.durations.txt; step hard_rules $rc
$PY -m exp_output.fundamentals_acceptance.jazz_en.check_words_en $D/$N.abc 2>&1 | tee $C.words.txt; step word_rules $?
$PY -m scripts.music_symbolic.build $D/$N.abc --out $D/build/$N --to score --tessitura 67 > $C.score_stage.txt 2>&1; step score_stage $?
done
N=$v; $PY -m exp_output.fundamentals_acceptance.jazz_en.test_same_music $v 2>&1 | tee $D/checks/same_music_$v.txt; step same_music $?
echo "RESULT $v:${bad:- all pass}"; case "$bad" in "") exit 0;; */score_*|*/same_music*) exit 1;; *) exit 3;; esac
