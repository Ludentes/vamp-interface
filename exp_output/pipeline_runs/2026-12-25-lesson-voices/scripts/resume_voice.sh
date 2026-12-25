#!/usr/bin/env bash
# After a crash of OpenUtau in the vibrato pass (blues_en_original, a race while it loads the project): that pass and the mix again.
# One draft -> sung build (CHiAKi, vibrato added), as in 2026-12-23-jazz/scripts/build_voice.sh without the guides.
# Usage: resume_voice.sh NAME ru|en TRANSPOSE natural|straight
set -euo pipefail
REPO=/home/newub/w/vamp-interface; cd "$REPO"; export PYTHONPATH=$REPO
R=exp_output/pipeline_runs/2026-12-25-lesson-voices; S=exp_output/fundamentals_acceptance/scripts
n=$1 lang=$2 tr=$3 feel=$4; source $S/ou_env.sh; PY=$REPO/.venv-music/bin/python; cfg=$REPO/exp_output/guide_singers_ru/scripts/cfg_chi_pexp60.json
d=$R/drafts/$n.abc; raw=$R/builds/${n}_raw; out=$R/builds/$n; log=$R/logs/build_$n.log; mkdir -p $raw $out
if [ $lang = en ]; then B="$PY $R/scripts/build_en.py"; P=English; else B="$PY -m scripts.music_symbolic.build"; P=Russian; fi
F=""; [ $feel = straight ] && F="--feel straight"
dotnet /home/newub/w/openutau/harness-artifacts-symbolic/bin/OuHeadless/release/OuHeadless.dll --in $out/openutau/vocal_vib_in.ustx --out-dir $out/openutau --name vocal_vib \
  --phonemizer OpenUtau.Core.DiffSinger.DiffSinger${P}Phonemizer --edits $out/openutau/edits_vib.json --singer "CHiAKi v1.8.1" > $out/openutau/vocal_vib.log 2>&1
mv $out/openutau/vocal_vib.wav $out/audio/vocal_dry.wav
$B $d --out $out --voice-config $cfg --tempo flat --transpose="$tr" --from mix --to mix $F >> $log 2>&1
echo "$n done"
