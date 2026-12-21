#!/usr/bin/env bash
# The four pitch-model base arms (no vibrato, no curve offsets), sequential, CPU.
cd /home/newub/w/vamp-interface
G=exp_output/guide_singers_ru
for a in okt_pexp60 chi_pexp60 okt_pexp100 chi_pexp100; do
  echo "$(date -Is) start $a"; bash $G/scripts/build_arm.sh v3b_ru_c1f $a $G/scripts/cfg_$a.json || echo "FAILED $a"; echo "$(date -Is) end $a"
done
