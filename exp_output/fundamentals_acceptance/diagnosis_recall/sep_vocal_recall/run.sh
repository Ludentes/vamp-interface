#!/usr/bin/env bash
# Harness v1.4 recall on the SEPARATED vocals (Kim mel-band roformer stems made by the swing measures) of three jazz arms:
# carved band (C1), voice-only (A1), band -12 dB (B3). Question: is the carved covers' lower recall (0.65 vs 0.82) ACE's
# own band masking the words in the output mix, or the singing itself? Same lyrics file and score MIDI for all arms.
cd /home/newub/w/vamp-interface
F=exp_output/fundamentals_acceptance
O=$F/diagnosis_recall/sep_vocal_recall
MID=$F/spike_carve/guides/jazz_ru_a1_tr5_pexp60fixvib_c1_acc-texture_full_score_sung.mid
LYR=data/song_spec/lyrics/umka_jazz.ru.txt
for f in $F/spike_carve/vocals/c1_s*.flac $F/spike_thin_band/vocals/a1_s*.flac $F/spike_thin_band/vocals/b3_s*.flac; do
  n=$(basename $f .flac); [ -s $O/$n.json ] && continue
  bash scripts/music_eval/uvrun.sh python -m scripts.music_eval.evaluate $f --score $MID --lyrics $LYR --lang ru \
    --no-aesthetics --out $O/$n.json > $O/$n.log 2>&1 || echo "FAIL $n"
done
