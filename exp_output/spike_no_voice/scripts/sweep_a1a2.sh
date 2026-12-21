#!/usr/bin/env bash
# SUPERSEDED before running (adversarial review): flat sine/flute carriers, A2 dropped. Kept for the record; see sweep_v2.sh.
# A1 (codes Awata, start voiceless) and A2 (both voiceless), carriers sine and flute, K=2, cs 1.0, capA_dry, acute, seeds 1-4.
set -euo pipefail
cd /home/newub/w/vamp-interface
S=exp_output/spike_no_voice
A0G=exp_output/guide_pitch_ru/guides/v3b_ru_c1f_pexp60fixvib_full.json
C="python3 $S/scripts/run_cover.py --lyrics data/song_spec/lyrics/umka.v3b.ru.txt --lang ru --lyric-mode acute --caption capA_dry --strength 1.0 --noise-start 2 --seeds 1-4"
for car in sine flute; do
  $C --guide $A0G --start-guide $S/guides/v3b_ru_c1f_$car.json --cell A1_$car
  $C --guide $S/guides/v3b_ru_c1f_$car.json --cell A2_$car
done
