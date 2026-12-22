#!/usr/bin/env bash
cd /home/newub/w/vamp-interface; S=exp_output/fundamentals_acceptance/spike_blues_tempo
for b in 90 76; do bash $S/scripts/run_arm.sh t$b $S/guides/blues_t${b}_tr1_pexp60fixvib_acc-none_full.json blues_shuffle 1-8; done
echo ALLDONE >> $S/logs/covers.log
