#!/usr/bin/env bash
# Copied from exp_output/guide_pitch_p1/scripts (P1); only the archive path changed (vib: base arm parameter, pitch_vowels popped).
# One guide arm: copy a final_v3 build, re-run its vocal..mix stages with a voice config (Awata, clr 4, plus the arm's
# pitch settings), then the production guide path (scripts/music_symbolic/guide.py, steady accompaniment) and the
# full-length "orig" copy (ace_en_cover/scripts/make_guides.py), as the ace_en_cover / ace_ru_cover guides were made.
# Usage: build_arm.sh BUILD ARM CONFIG_JSON      e.g. build_arm.sh v3b_en_r1f pexp100 scripts/cfg_pexp100.json
set -euo pipefail
b=$1 arm=$2 cfg=$(realpath "$3")
REPO=/home/newub/w/vamp-interface; cd "$REPO"
G=exp_output/guide_pitch_ru
source $G/scripts/ou_env.sh
src=exp_output/final_v3/builds/$b out=$G/builds/${b}_$arm
mkdir -p "$out"
rsync -a --exclude 'audio/*.wav' --exclude 'final/' "$src/" "$out/"
draft=$(python3 -c "import json;print(json.load(open('$src/logs/score.json'))['draft'])")
U="bash exp_output/music_symbolic/probes/uvrun.sh python"
$U -m scripts.music_symbolic.build "$draft" --out "$out" --voice-config "$cfg" --tempo flat --from vocal --to mix \
  > $G/logs/build_${b}_$arm.log 2>&1
$U -m scripts.music_symbolic.guide "$out" "${b}_$arm" $G/guides >> $G/logs/build_${b}_$arm.log 2>&1
cp $G/guides/${b}_${arm}_score.mid $G/guides/${b}_${arm}_score_sung.mid
$U exp_output/ace_en_cover/scripts/make_guides.py $G/guides/${b}_$arm.json orig $G/guides --name ${b}_${arm}_full \
  >> $G/logs/build_${b}_$arm.log 2>&1
tail -n 1 $G/logs/build_${b}_$arm.log
