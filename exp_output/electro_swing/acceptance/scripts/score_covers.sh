#!/usr/bin/env bash
# Score the covers and plain baselines: harness v1.4 (GigaAM for RU), note hits, timing probe (swing ratio, pushes kept,
# on the swung guide's times), guide-copy and pitch-motion probes. Then picks.py.
cd /home/newub/w/vamp-interface
A=exp_output/electro_swing/acceptance
python3 $A/scripts/score.py 'cov_*'
python3 $A/scripts/score.py 'plain_*'
bash $A/scripts/note_hits.sh 'cov_*' note_hits_cov > /dev/null
bash $A/scripts/timing_covers.sh
bash $A/scripts/leak.sh 'cov_*' cov > /dev/null
python3 $A/scripts/picks.py
