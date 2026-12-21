#!/usr/bin/env bash
# Copied from exp_output/guide_pitch_p1/scripts (P1); only the archive path changed (vib: base arm parameter, pitch_vowels popped).
# "pexp 100 + vibrato" arm: the pexp100 arm's USTX (with the pitch model's PITD) + add_vibrato.py, rendered by the
# headless harness from the USTX (load_rendered_pitch off, so the PITD is kept, not re-sampled), then the copied
# build's mix stage and the same guide path as build_arm.sh.
# Usage: build_vib_arm.sh BUILD            [BASE_ARM=pexp100fix]   (needs builds/BUILD_BASE_ARM)
set -euo pipefail
REPO=/home/newub/w/vamp-interface; cd "$REPO"
b=$1 base=${2:-pexp100fix} arm=${base}vib
G=exp_output/guide_pitch_ru
source $G/scripts/ou_env.sh
src=$G/builds/${b}_$base out=$G/builds/${b}_$arm
mkdir -p "$out"
rsync -a --exclude 'audio/vocal_dry.wav' --exclude 'final/' "$src/" "$out/"
python3 $G/scripts/add_vibrato.py "$src/openutau/vocal.ustx" "$out/openutau/vocal_vib_in.ustx" > $G/logs/build_${b}_$arm.log
lang=$(python3 -c "import json;print(json.load(open('$src/logs/score.json'))['lang'])")
phon=OpenUtau.Core.DiffSinger.DiffSinger$([ "$lang" = ru ] && echo Russian || echo English)Phonemizer
python3 -c "import json;e=json.load(open('$src/openutau/edits.json'));e.pop('load_rendered_pitch');e.pop('pitch_vowels',None);json.dump(e,open('$out/openutau/edits_vib.json','w'),indent=1)"
dotnet /home/newub/w/openutau/harness-artifacts-symbolic/bin/OuHeadless/release/OuHeadless.dll --in "$out/openutau/vocal_vib_in.ustx" \
  --out-dir "$out/openutau" --name vocal_vib --phonemizer $phon --edits "$out/openutau/edits_vib.json" --singer "Awata Weak v3" \
  > "$out/openutau/vocal_vib.log" 2>&1
mv "$out/openutau/vocal_vib.wav" "$out/audio/vocal_dry.wav"
draft=$(python3 -c "import json;print(json.load(open('$src/logs/score.json'))['draft'])")
U="bash exp_output/music_symbolic/probes/uvrun.sh python"
$U -m scripts.music_symbolic.build "$draft" --out "$out" --voice-config $G/scripts/cfg_pexp100fix.json --tempo flat --from mix --to mix \
  >> $G/logs/build_${b}_$arm.log 2>&1
$U -m scripts.music_symbolic.guide "$out" "${b}_$arm" $G/guides >> $G/logs/build_${b}_$arm.log 2>&1
cp $G/guides/${b}_${arm}_score.mid $G/guides/${b}_${arm}_score_sung.mid
$U exp_output/ace_en_cover/scripts/make_guides.py $G/guides/${b}_$arm.json orig $G/guides --name ${b}_${arm}_full \
  >> $G/logs/build_${b}_$arm.log 2>&1
tail -n 1 $G/logs/build_${b}_$arm.log
