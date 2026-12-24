#!/usr/bin/env bash
# One draft -> sung build -> voice-only guide (V) carved band guide without bass (D) and with bass (F).
# build.sh with the singer as an argument. Usage: build_voice.sh DRAFT TRANSPOSE SINGER CONFIG [BASE_DRAFT CURVES_JSON]
# BASE_DRAFT: reuse its raw build (one pitch line for both arms) and add constant curve offsets, e.g. '{"tenc": -20, "brec": 25}'.
set -euo pipefail
REPO=/home/newub/w/vamp-interface; cd "$REPO"; export PYTHONPATH=$REPO
R=exp_output/pipeline_runs/2026-12-23-blues; S=exp_output/fundamentals_acceptance/scripts
n=$1 tr=$2 SINGER="${3:?singer}" CFG="${4:?voice config}" BASE="${5:-}" EXTRA="${6:-}"; source $S/ou_env.sh; PY=$REPO/.venv-music/bin/python; cfg=$(realpath $CFG)
d=$R/drafts/$n.abc; raw=$R/builds/${n}_raw; out=$R/builds/$n; log=$R/logs/build_$n.log; mkdir -p $raw $out
if [ -n "$BASE" ]; then raw=$R/builds/${BASE}_raw; else $PY -m scripts.music_symbolic.build $d --out $raw --voice-config "$cfg" --tempo flat --transpose="$tr" --from score --to mix > $log 2>&1; fi
rsync -a --exclude 'audio/vocal_dry.wav' --exclude 'final/' $raw/ $out/
$PY $S/add_vibrato.py $raw/openutau/vocal.ustx $out/openutau/vocal_vib_in.ustx >> $log
$PY -c "import json;e=json.load(open('$raw/openutau/edits.json'));e.pop('load_rendered_pitch');e.pop('pitch_vowels',None);e['curves']={**e.get('curves',{}),**json.loads('''${EXTRA:-{\}}''')};json.dump(e,open('$out/openutau/edits_vib.json','w'),indent=1)"
dotnet /home/newub/w/openutau/harness-artifacts-symbolic/bin/OuHeadless/release/OuHeadless.dll --in $out/openutau/vocal_vib_in.ustx --out-dir $out/openutau --name vocal_vib \
  --phonemizer OpenUtau.Core.DiffSinger.DiffSingerRussianPhonemizer --edits $out/openutau/edits_vib.json --singer "$SINGER" > $out/openutau/vocal_vib.log 2>&1
mv $out/openutau/vocal_vib.wav $out/audio/vocal_dry.wav
$PY -m scripts.music_symbolic.build $d --out $out --voice-config "$cfg" --tempo flat --transpose="$tr" --from mix --to mix >> $log 2>&1
$PY $R/scripts/make_comp_stem.py $n >> $log 2>&1
$PY -m scripts.music_symbolic.guide $out ${n}_v $R/guides --acc none >> $log 2>&1
$PY $R/scripts/nobass_guide.py $out ${n}_d $R/guides --acc texture >> $log 2>&1
$PY $R/scripts/fullband_guide.py $out ${n}_f $R/guides --acc texture >> $log 2>&1
for g in ${n}_v_acc-none ${n}_d_acc-texture ${n}_f_acc-texture; do cp $R/guides/${g}_score.mid $R/guides/${g}_score_sung.mid
  $PY exp_output/ace_en_cover/scripts/make_guides.py $R/guides/$g.json orig $R/guides --name ${g}_full >> $log 2>&1; done
grep -h clearance $log | tail -1 | cut -c1-500
