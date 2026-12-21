#!/usr/bin/env bash
# Redesigned arms (spec "Revised after the adversarial review"). Production cell: K=2, cs 1.0, capA_dry, acute, seeds 1-4,
# ComfyUI on 8244. A0 itself = existing guide_pitch_ru takes (workflow-checked). Cells:
#   A0K3      codes Awata, start Awata, K=3                (timbre anchor at equal pitch motion)
#   CawScar   codes Awata, start f0 carrier                (A1, split guide)
#   CcarSaw   codes f0 carrier, start Awata                (attributes the effect to the start)
#   CcarScar  codes and start f0 carrier                   (no Awata at all; word timing only via carrier envelope)
#   SELF      codes Awata, start = A0-cell take at seed 5  (ACE's own voice on our notes)
#   TREF      A0 + timbre reference = separated vocal of the ACE plain RU take (ace_ru_cover H3 ref)
#   CawSsine  codes Awata, start flat sine                 (secondary: the flatness effect; measured, not listened)
set -euo pipefail
cd /home/newub/w/vamp-interface
S=exp_output/spike_no_voice
A0G=exp_output/guide_pitch_ru/guides/v3b_ru_c1f_pexp60fixvib_full.json
CAR=$S/guides/v3b_ru_c1f_f0car.json
C="python3 $S/scripts/run_cover.py --lyrics data/song_spec/lyrics/umka.v3b.ru.txt --lang ru --lyric-mode acute --caption capA_dry --strength 1.0"
$C --guide $A0G --noise-start 2 --seeds 5-5 --cell A0rerun
[ -f $S/guides/self_src.json ] || .venv-music/bin/python -I $S/scripts/make_self_source.py
$C --guide $A0G --noise-start 3 --seeds 1-4 --cell A0K3
$C --guide $A0G --start-guide $CAR --noise-start 2 --seeds 1-4 --cell CawScar
$C --guide $CAR --start-guide $A0G --noise-start 2 --seeds 1-4 --cell CcarSaw
$C --guide $CAR --noise-start 2 --seeds 1-4 --cell CcarScar
$C --guide $A0G --start-guide $S/guides/self_src.json --noise-start 2 --seeds 1-4 --cell SELF
$C --guide $A0G --noise-start 2 --timbre-ref exp_output/ace_ru_cover/audio/ref_v3_ru_plain_vocals.wav --seeds 1-4 --cell TREF
$C --guide $A0G --start-guide $S/guides/v3b_ru_c1f_sine.json --noise-start 2 --seeds 1-4 --cell CawSsine
