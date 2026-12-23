#!/usr/bin/env bash
# spike_blues_phrase (from spike_blues_tempo/scripts/build_tempo_guide.sh): exp_output/fundamentals_acceptance/scripts/build_guide.sh adapted (draft + out dir in this folder,
# transpose +1 as the acceptance build, guide with --acc none). Usage: build_phrase_guide.sh 60|76|90
set -euo pipefail
REPO=/home/newub/w/vamp-interface; cd "$REPO"
F=exp_output/fundamentals_acceptance; T=$F/spike_blues_phrase; S=$F/scripts
bpm=$1 tr=1
source $S/ou_env.sh
PY=$REPO/.venv-music/bin/python
cfg=$(realpath $S/cfg_ru_pexp60fix.json)
d=$T/drafts/blues_p${bpm}.abc
b=blues_p${bpm}_tr${tr}_pexp60fix
out=$T/builds/$b vout=$T/builds/${b}vib
mkdir -p $T/logs $T/guides "$out"
log=$T/logs/build_${b}.log
BLD="-m scripts.music_symbolic.build"
$PY $BLD $d --out "$out" --voice-config "$cfg" --tempo flat --transpose "$tr" --from score --to mix > "$log" 2>&1
mkdir -p "$vout"
rsync -a --exclude 'audio/vocal_dry.wav' --exclude 'final/' "$out/" "$vout/"
$PY $S/add_vibrato.py "$out/openutau/vocal.ustx" "$vout/openutau/vocal_vib_in.ustx" >> "$log"
phon=OpenUtau.Core.DiffSinger.DiffSingerRussianPhonemizer
$PY -c "import json;e=json.load(open('$out/openutau/edits.json'));e.pop('load_rendered_pitch');e.pop('pitch_vowels',None);json.dump(e,open('$vout/openutau/edits_vib.json','w'),indent=1)"
dotnet /home/newub/w/openutau/harness-artifacts-symbolic/bin/OuHeadless/release/OuHeadless.dll --in "$vout/openutau/vocal_vib_in.ustx" \
  --out-dir "$vout/openutau" --name vocal_vib --phonemizer $phon --edits "$vout/openutau/edits_vib.json" --singer "Awata Weak v3" \
  > "$vout/openutau/vocal_vib.log" 2>&1
mv "$vout/openutau/vocal_vib.wav" "$vout/audio/vocal_dry.wav"
$PY $BLD $d --out "$vout" --voice-config "$cfg" --tempo flat --transpose "$tr" --from mix --to mix >> "$log" 2>&1
bb=${b}vib
$PY -m scripts.music_symbolic.guide $T/builds/$bb $bb $T/guides --acc none >> "$log" 2>&1
g=${bb}_acc-none
cp $T/guides/${g}_score.mid $T/guides/${g}_score_sung.mid
$PY exp_output/ace_en_cover/scripts/make_guides.py $T/guides/$g.json orig $T/guides --name ${g}_full >> "$log" 2>&1
tail -n 2 "$log"
