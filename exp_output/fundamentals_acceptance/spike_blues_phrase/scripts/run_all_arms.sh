#!/usr/bin/env bash
cd /home/newub/w/vamp-interface; F=exp_output/fundamentals_acceptance; S=$F/spike_blues_phrase
for b in 60 76 90; do bash $S/scripts/run_arm.sh p$b $S/guides/blues_p${b}_tr1_pexp60fixvib_acc-none_full.json 1-8 || echo FAIL p$b; done
bash $S/scripts/run_arm.sh t90l $F/spike_blues_tempo/guides/blues_t90_tr1_pexp60fixvib_acc-none_full.json 1-8 || echo FAIL t90l
echo ALLDONE >> $S/logs/covers.log
