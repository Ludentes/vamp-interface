#!/usr/bin/env bash
# Render stage, guide build for one draft (copied from exp_output/guide_pitch_p1/scripts/build_arm.sh + build_vib_arm.sh,
# with the electro accompaniment and the chosen tessitura):
#   1. build.py from `score` with --tessitura TESS, --tempo flat, the voice config (pitch model on), to `mix`
#      -> builds/<draft>_<tag>_<cfgname>
#   2. vibrato after the pitch load (add_vibrato.py on the rendered USTX, re-rendered by OuHeadless with
#      load_rendered_pitch off so the model's PITD is kept), mix stage again -> builds/<draft>_<tag>_<cfgname>vib
#   3. scripts/music_symbolic/guide.py --acc electro (straight timing) -> guides/<draft>_<tag>_<cfgname>vib_acc-electro*
#      plus the full-length "orig" copy with a score_sung MIDI (make_guides.py), as the P1 / RU guides were made.
# Usage: build_guide.sh DRAFT CFG_JSON TESS [SWING]   e.g. build_guide.sh es_en_a1 scripts/cfg_en_pexp100.json 67 1.5
# NOPUSH=1 (env): the no-push twin (scripts/build_nopush.py wraps build.py; builds get an _np tag).
# SWING: score-level swing (scripts/swing_tempo.py between the tempo and vocal stages); builds get a _sw<r*10> tag.
set -euo pipefail
REPO=/home/newub/w/vamp-interface; cd "$REPO"
A=exp_output/electro_swing/acceptance
d=$1 cfg=$(realpath "$2") tess=$3 swing=${4:-}
source $A/scripts/ou_env.sh
cname=$(basename "$cfg" .json); cname=${cname#cfg_}; cname=${cname#en_}; cname=${cname#ru_}
b=${d}_t${tess}_${cname}
[ -n "$swing" ] && b=${d}_t${tess}_sw$(python3 -c "print(f'{$swing*10:g}')")_${cname}
out=$A/builds/$b vout=$A/builds/${b}vib
mkdir -p $A/logs $A/guides "$out"
U="bash exp_output/music_symbolic/probes/uvrun.sh python"
BLD="-m scripts.music_symbolic.build"
if [ -n "${NOPUSH:-}" ]; then b=${b/_t${tess}_/_t${tess}_np_}; out=$A/builds/$b vout=$A/builds/${b}vib; mkdir -p "$out"; BLD="$A/scripts/build_nopush.py $d"; fi
log=$A/logs/build_${b}.log
if [ -n "$swing" ]; then
  $U $BLD $A/drafts/$d.abc --out "$out" --voice-config "$cfg" --tempo flat --tessitura "$tess" \
    --from score --to tempo > "$log" 2>&1
  $U $A/scripts/swing_tempo.py "$out" --ratio "$swing" >> "$log" 2>&1
  $U $BLD $A/drafts/$d.abc --out "$out" --voice-config "$cfg" --tempo flat --tessitura "$tess" \
    --from vocal --to mix >> "$log" 2>&1
else
  $U $BLD $A/drafts/$d.abc --out "$out" --voice-config "$cfg" --tempo flat --tessitura "$tess" \
    --from score --to mix > "$log" 2>&1
fi
# vibrato arm
mkdir -p "$vout"
rsync -a --exclude 'audio/vocal_dry.wav' --exclude 'final/' "$out/" "$vout/"
python3 $A/scripts/add_vibrato.py "$out/openutau/vocal.ustx" "$vout/openutau/vocal_vib_in.ustx" >> "$log"
lang=$(python3 -c "import json;print(json.load(open('$out/logs/score.json'))['lang'])")
phon=OpenUtau.Core.DiffSinger.DiffSinger$([ "$lang" = ru ] && echo Russian || echo English)Phonemizer
python3 -c "import json;e=json.load(open('$out/openutau/edits.json'));e.pop('load_rendered_pitch');e.pop('pitch_vowels',None);json.dump(e,open('$vout/openutau/edits_vib.json','w'),indent=1)"
dotnet /home/newub/w/openutau/harness-artifacts-symbolic/bin/OuHeadless/release/OuHeadless.dll --in "$vout/openutau/vocal_vib_in.ustx" \
  --out-dir "$vout/openutau" --name vocal_vib --phonemizer $phon --edits "$vout/openutau/edits_vib.json" --singer "Awata Weak v3" \
  > "$vout/openutau/vocal_vib.log" 2>&1
mv "$vout/openutau/vocal_vib.wav" "$vout/audio/vocal_dry.wav"
$U $BLD $A/drafts/$d.abc --out "$vout" --voice-config "$cfg" --tempo flat --tessitura "$tess" \
  --from mix --to mix >> "$log" 2>&1
for bb in $b ${b}vib; do
  if [ -n "$swing" ]; then $U $A/scripts/guide_swing.py $A/builds/$bb $bb $A/guides --acc electro >> "$log" 2>&1
  else $U -m scripts.music_symbolic.guide $A/builds/$bb $bb $A/guides --acc electro >> "$log" 2>&1; fi
  g=${bb}_acc-electro
  cp $A/guides/${g}_score.mid $A/guides/${g}_score_sung.mid
  $U exp_output/ace_en_cover/scripts/make_guides.py $A/guides/$g.json orig $A/guides --name ${g}_full >> "$log" 2>&1
done
tail -n 2 "$log"
