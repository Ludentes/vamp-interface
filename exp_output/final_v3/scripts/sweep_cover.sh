#!/usr/bin/env bash
# Cover sweep for one song: guide x cover strength {0.7, 0.85, 1.0} (0.5 dropped: it destroyed the words in the stress
# study) x caption {dry, capA_dry} x timbre none (voice from the caption), seeds 1-4. RU lyrics in acute mode
# (exp_output/ace_stress/report.md), EN plain. Usage: sweep_cover.sh SONG GUIDE_NAME [SEEDS]
set -uo pipefail
cd /home/newub/w/vamp-interface
song=$1 guide=$2 seeds=${3:-1-4}
lm=plain; [[ $song == *_ru ]] && lm=acute
for cap in dry capA_dry; do for cs in 1.0 0.85 0.7; do
  python3 exp_output/final_v3/scripts/run_ace.py cover --song $song --guide exp_output/final_v3/guides/$guide.json \
    --strength $cs --caption $cap --lyric-mode $lm --seeds $seeds
done; done
