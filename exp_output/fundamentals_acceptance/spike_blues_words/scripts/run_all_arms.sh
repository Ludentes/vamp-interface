#!/usr/bin/env bash
# B0 baseline, FAST (1.5x guide), CAP (neutral caption) on the shard, seeds 1-8 each.
cd /home/newub/w/vamp-interface; S=exp_output/fundamentals_acceptance/spike_blues_words; F=exp_output/fundamentals_acceptance
bash $S/scripts/run_arm.sh b0 $F/spike_thin_band/guides/blues_ru_a1_tr1_pexp60fixvib_acc-none_full.json blues_shuffle 1-8
bash $S/scripts/run_arm.sh fast $S/guides/blues_fast15.json blues_shuffle 1-8
bash $S/scripts/run_arm.sh cap $F/spike_thin_band/guides/blues_ru_a1_tr1_pexp60fixvib_acc-none_full.json neutral_dry 1-8
echo ALLDONE >> $S/logs/covers.log
