#!/usr/bin/env bash
# Guide build for one fundamentals draft (adapted from exp_output/electro_swing/acceptance/scripts/build_guide.sh):
#   1. build.py from `score` at TRANSPOSE (flat tempo, RU voice config pexp60 + ru/x,ru/y pitch_vowels) to `mix`
#   2. vibrato after the pitch load (add_vibrato.py), OuHeadless re-render with load_rendered_pitch off, mix again
#   3. guide.py --acc texture (the style's own pattern-engine stem + kit) and the full-length "orig" copy with a
#      score_sung MIDI (make_guides.py), as the P1 / RU / electro guides were made.
# Usage: build_guide.sh SONG TRANSPOSE      SONG = blues | jazz | modal (draft data/song_spec/drafts/fundamentals/SONG_ru_a1.abc)
set -euo pipefail
REPO=/home/newub/w/vamp-interface; cd "$REPO"
F=exp_output/fundamentals_acceptance
song=$1 tr=$2
S=$F/scripts; C=$F/spike_jazz_words/straight
source $S/ou_env.sh; export PYTHONPATH=$REPO
PY=$REPO/.venv-music/bin/python
cfg=$(realpath $S/cfg_ru_pexp60fix.json)
d=data/song_spec/drafts/fundamentals/${song}_ru_a1.abc
b=${song}_ru_a1_tr${tr}_pexp60fix
out=$C/builds/$b vout=$C/builds/${b}vib
mkdir -p $C/logs $C/guides "$out"
log=$C/logs/build_${b}.log
BLD="exp_output/fundamentals_acceptance/spike_jazz_words/scripts/spike_build.py"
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
for bb in $b ${b}vib; do
  $PY -m scripts.music_symbolic.guide $C/builds/$bb $bb $C/guides --acc texture >> "$log" 2>&1
  g=${bb}_acc-texture
  cp $C/guides/${g}_score.mid $C/guides/${g}_score_sung.mid
  $PY exp_output/ace_en_cover/scripts/make_guides.py $C/guides/$g.json orig $C/guides --name ${g}_full >> "$log" 2>&1
done
tail -n 2 "$log"
