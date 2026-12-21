#!/usr/bin/env bash
# Copied from exp_output/guide_pitch_ru/scripts/build_arm.sh; archive path changed, everything under nice -n 15, CPU only.
# One guide arm: copy the final_v3 build, re-run its vocal..mix stages with a voice config (singer + pitch settings),
# then the production guide path (scripts/music_symbolic/guide.py) and the full-length "orig" copy (make_guides.py).
# Usage: build_arm.sh BUILD ARM CONFIG_JSON      e.g. build_arm.sh v3b_ru_c1f okt_pexp60 scripts/cfg_okt_pexp60.json
set -euo pipefail
b=$1 arm=$2 cfg=$(realpath "$3")
REPO=/home/newub/w/vamp-interface; cd "$REPO"
G=exp_output/guide_singers_ru
source $G/scripts/ou_env.sh
src=exp_output/final_v3/builds/$b out=$G/builds/${b}_$arm
mkdir -p "$out"
rsync -a --exclude 'audio/*.wav' --exclude 'final/' "$src/" "$out/"
draft=$(python3 -c "import json;print(json.load(open('$src/logs/score.json'))['draft'])")
U="nice -n 15 bash exp_output/music_symbolic/probes/uvrun.sh python"
$U -m scripts.music_symbolic.build "$draft" --out "$out" --voice-config "$cfg" --tempo flat --from vocal --to mix \
  > $G/logs/build_${b}_$arm.log 2>&1
$U -m scripts.music_symbolic.guide "$out" "${b}_$arm" $G/guides >> $G/logs/build_${b}_$arm.log 2>&1
cp $G/guides/${b}_${arm}_score.mid $G/guides/${b}_${arm}_score_sung.mid
$U exp_output/ace_en_cover/scripts/make_guides.py $G/guides/${b}_$arm.json orig $G/guides --name ${b}_${arm}_full \
  >> $G/logs/build_${b}_$arm.log 2>&1
tail -n 1 $G/logs/build_${b}_$arm.log
