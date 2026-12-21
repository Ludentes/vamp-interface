#!/usr/bin/env bash
# Causal probe: re-render P1's RU pexp100 vocal pass with the scratch DLL (Program.cs + pitch_vowels) and the same
# inputs, with edits {pexp 100, clr 4, load_rendered_pitch, pitch_vowels [ru/x, ru/y]}; then note fidelity.
# Usage: direct_fix_probe.sh DLL
set -euo pipefail
DLL=$1
G=/home/newub/w/vamp-interface/exp_output/guide_pitch_ru
source $G/scripts/ou_env.sh
src=/home/newub/w/vamp-interface/exp_output/guide_pitch_p1/builds/v3b_ru_c1f_pexp100
out=$G/probes/direct_fix; mkdir -p $out/openutau $out/audio $out/logs
cp $src/logs/score.json $out/logs/
python3 -c "import json;e=json.load(open('$src/openutau/edits.json'));e['pitch_vowels']=['ru/x','ru/y'];json.dump(e,open('$out/openutau/edits.json','w'),indent=1)"
dotnet $DLL --in $src/midi/vocal.mid --out-dir $out/openutau --name vocal --phonemizer OpenUtau.Core.DiffSinger.DiffSingerRussianPhonemizer \
  --edits $out/openutau/edits.json --singer "Awata Weak v3" > $out/openutau/vocal.log 2>&1
mv $out/openutau/vocal.wav $out/audio/vocal_dry.wav
grep -n "pitch model\|rendered pitch" $out/openutau/vocal.log
