#!/usr/bin/env bash
# Default renders unchanged: re-render the production vocal pass of a final_v3 build (its own midi/vocal.mid and
# openutau/edits.json, no pitch keys) with a given harness DLL and compare sha256 with the build's audio/vocal_dry.wav.
# Usage: default_identity.sh DLL BUILD
set -euo pipefail
DLL=$1 b=$2
G=/home/newub/w/vamp-interface/exp_output/guide_pitch_ru
source $G/scripts/ou_env.sh
src=/home/newub/w/vamp-interface/exp_output/final_v3/builds/$b
out=$G/results/identity/$b; mkdir -p $out
lang=$(python3 -c "import json;print(json.load(open('$src/logs/score.json'))['lang'])")
phon=OpenUtau.Core.DiffSinger.DiffSinger$([ "$lang" = ru ] && echo Russian || echo English)Phonemizer
singer=$(python3 -c "import json;print(json.load(open('$src/logs/vocal.json'))['singer'])")
dotnet $DLL --in $src/midi/vocal.mid --out-dir $out --name vocal --phonemizer $phon --edits $src/openutau/edits.json \
  --singer "$singer" > $out/vocal.log 2>&1
a=$(sha256sum < $out/vocal.wav | cut -c1-16); r=$(sha256sum < $src/audio/vocal_dry.wav | cut -c1-16)
cmp -s $out/vocal.ustx $src/openutau/vocal.ustx && u=same || u=DIFF
echo "$b new=$a production=$r $([ $a = $r ] && echo IDENTICAL || echo DIFFERENT) ustx=$u"
rm $out/vocal.wav
