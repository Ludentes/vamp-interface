#!/usr/bin/env bash
# One draft -> sung build -> voice-only guide (V) and carved band guide without bass (D).
# Usage: build.sh DRAFT_NAME TRANSPOSE   (drafts/DRAFT_NAME.abc). The Russian run's build.sh with three changes: the English
# phonemizer; the English voice (Awata, pexp 100, vibrato added after the pitch load: docs/research/2026-12-21-guide-pitch-model-en.md);
# build_en.py, which adds this song's own pronunciations.
set -euo pipefail
REPO=/home/newub/w/vamp-interface; cd "$REPO"; export PYTHONPATH=$REPO
R=exp_output/pipeline_runs/2026-12-23-jazz-en; S=exp_output/fundamentals_acceptance/scripts
n=$1 tr=$2; source $S/ou_env.sh; PY=$REPO/.venv-music/bin/python; cfg=$(realpath exp_output/guide_pitch_p1/scripts/cfg_pexp100.json)
d=$R/drafts/$n.abc; raw=$R/builds/${n}_raw; out=$R/builds/$n; log=$R/logs/build_$n.log; mkdir -p $raw $out
$PY $R/scripts/build_en.py $d --out $raw --voice-config "$cfg" --tempo flat --transpose="$tr" --from score --to mix > $log 2>&1
rsync -a --exclude 'audio/vocal_dry.wav' --exclude 'final/' $raw/ $out/
$PY $S/add_vibrato.py $raw/openutau/vocal.ustx $out/openutau/vocal_vib_in.ustx >> $log
$PY -c "import json;e=json.load(open('$raw/openutau/edits.json'));e.pop('load_rendered_pitch');e.pop('pitch_vowels',None);json.dump(e,open('$out/openutau/edits_vib.json','w'),indent=1)"
dotnet /home/newub/w/openutau/harness-artifacts-symbolic/bin/OuHeadless/release/OuHeadless.dll --in $out/openutau/vocal_vib_in.ustx --out-dir $out/openutau --name vocal_vib \
  --phonemizer OpenUtau.Core.DiffSinger.DiffSingerEnglishPhonemizer --edits $out/openutau/edits_vib.json --singer "Awata Weak v3" > $out/openutau/vocal_vib.log 2>&1
mv $out/openutau/vocal_vib.wav $out/audio/vocal_dry.wav
$PY $R/scripts/build_en.py $d --out $out --voice-config "$cfg" --tempo flat --transpose="$tr" --from mix --to mix >> $log 2>&1
$PY $R/scripts/make_comp_stem.py $n >> $log 2>&1
$PY -m scripts.music_symbolic.guide $out ${n}_v $R/guides --acc none >> $log 2>&1
$PY $R/scripts/nobass_guide.py $out ${n}_d $R/guides --acc texture >> $log 2>&1
for g in ${n}_v_acc-none ${n}_d_acc-texture; do cp $R/guides/${g}_score.mid $R/guides/${g}_score_sung.mid
  $PY exp_output/ace_en_cover/scripts/make_guides.py $R/guides/$g.json orig $R/guides --name ${g}_full >> $log 2>&1; done
grep -h clearance $log | tail -1 | cut -c1-500
