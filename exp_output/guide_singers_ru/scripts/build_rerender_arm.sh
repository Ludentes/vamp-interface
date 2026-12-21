#!/usr/bin/env bash
# Generalised from exp_output/guide_pitch_ru/scripts/build_vib_arm.sh (singer read from the base arm, optional
# vibrato, optional curve offsets). Takes a base arm's USTX (with the pitch model's PITD), optionally adds vibrato
# (add_vibrato.py, after the load so the load does not cancel it), and re-renders it with the headless harness with
# load_rendered_pitch OFF (the PITD is kept, not re-sampled), with the base arm's edits plus optional curve offsets
# (CURVES_JSON, e.g. '{"tenc": -20, "brec": 25}'). The variance model, if the singer has one, runs at render as
# always (OpenUtau feeds its predicted tension/breathiness/voicing plus the curve offsets to the acoustic model).
# Then the copied build's mix stage and the same guide path as build_arm.sh.
# Usage: build_rerender_arm.sh BUILD BASE_ARM NEW_ARM VIB(0|1) [CURVES_JSON]
set -euo pipefail
REPO=/home/newub/w/vamp-interface; cd "$REPO"
b=$1 base=$2 arm=$3 vib=$4 curves=${5:-}
G=exp_output/guide_singers_ru
source $G/scripts/ou_env.sh
src=$G/builds/${b}_$base out=$G/builds/${b}_$arm
mkdir -p "$out"
rsync -a --exclude 'audio/vocal_dry.wav' --exclude 'final/' "$src/" "$out/"
log=$G/logs/build_${b}_$arm.log; : > $log
if [ "$vib" = 1 ]; then
  python3 $G/scripts/add_vibrato.py "$src/openutau/vocal.ustx" "$out/openutau/rr_in.ustx" >> $log
else
  cp "$src/openutau/vocal.ustx" "$out/openutau/rr_in.ustx"
fi
singer=$(python3 -c "import json;print(json.load(open('$src/logs/vocal.json'))['singer'])")
lang=$(python3 -c "import json;print(json.load(open('$src/logs/score.json'))['lang'])")
phon=OpenUtau.Core.DiffSinger.DiffSinger$([ "$lang" = ru ] && echo Russian || echo English)Phonemizer
python3 - "$src/openutau/edits.json" "$out/openutau/edits_rr.json" "$curves" <<'PY'
import json, sys
e = json.load(open(sys.argv[1])); e.pop("load_rendered_pitch", None); e.pop("pitch_vowels", None)
if sys.argv[3]:
    e["curves"] = {**e.get("curves", {}), **json.loads(sys.argv[3])}
json.dump(e, open(sys.argv[2], "w"), indent=1)
print("edits:", json.dumps({k: v for k, v in e.items() if k != "offsets"}))
PY
cat "$out/openutau/edits_rr.json" | python3 -c "import json,sys;e=json.load(sys.stdin);print('curves',e['curves'])" >> $log
nice -n 15 dotnet /home/newub/w/openutau/harness-artifacts-symbolic/bin/OuHeadless/release/OuHeadless.dll --in "$out/openutau/rr_in.ustx" \
  --out-dir "$out/openutau" --name vocal_rr --phonemizer $phon --edits "$out/openutau/edits_rr.json" --singer "$singer" \
  > "$out/openutau/vocal_rr.log" 2>&1
mv "$out/openutau/vocal_rr.wav" "$out/audio/vocal_dry.wav"
# the mix stage reads no voice settings; the base arm's config is passed only because build.py takes one
draft=$(python3 -c "import json;print(json.load(open('$src/logs/score.json'))['draft'])")
U="nice -n 15 bash exp_output/music_symbolic/probes/uvrun.sh python"
$U -m scripts.music_symbolic.build "$draft" --out "$out" --tempo flat --from mix --to mix >> $log 2>&1
$U -m scripts.music_symbolic.guide "$out" "${b}_$arm" $G/guides >> $log 2>&1
cp $G/guides/${b}_${arm}_score.mid $G/guides/${b}_${arm}_score_sung.mid
$U exp_output/ace_en_cover/scripts/make_guides.py $G/guides/${b}_$arm.json orig $G/guides --name ${b}_${arm}_full >> $log 2>&1
tail -n 1 $log
