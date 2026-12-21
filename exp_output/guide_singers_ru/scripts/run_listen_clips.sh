#!/usr/bin/env bash
# Clip order shuffled with random.Random(20261221) (see report), so letters do not follow the arm list.
cd /home/newub/w/vamp-interface/exp_output/guide_singers_ru; G=$PWD; P=$PWD/../guide_pitch_ru; b=v3b_ru_c1f
args=()
for a in chi_pexp60vib okt_pexp60vib okt_pexp60vib_var chi_pexp60vib_var awata_pexp60fixvib; do
  if [ $a = awata_pexp60fixvib ]; then args+=("$a=$P/builds/${b}_pexp60fixvib=$P/guides/${b}_pexp60fixvib_full.json")
  else args+=("$a=$G/builds/${b}_$a=$G/guides/${b}_${a}_full.json"); fi
done
python3 -I scripts/make_listen_clips.py "${args[@]}"
