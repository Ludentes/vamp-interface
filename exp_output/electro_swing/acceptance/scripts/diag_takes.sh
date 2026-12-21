#!/usr/bin/env bash
# Diagnostic cells after the spike (EN, straight guide, seeds 1-4): why are melody numbers low?
#  diagA: capA_dry caption (production nocturne caption) instead of electro_swing, K=2
#  diagK3: electro_swing caption, noised start at step 3 (closer to the guide)
cd /home/newub/w/vamp-interface
A=exp_output/electro_swing/acceptance
G=$A/guides/es_en_a1_t67_pexp100vib_acc-electro_full.json
L=data/song_spec/lyrics/umka.v3.en.txt
python3 $A/scripts/run_cover.py --guide $G --lyrics $L --lang en --lyric-mode plain --caption capA_dry --strength 1.0 --noise-start 2 --seeds 1-4 --cell diagA_capA_en
python3 $A/scripts/run_cover.py --guide $G --lyrics $L --lang en --lyric-mode plain --caption electro_swing --strength 1.0 --noise-start 3 --seeds 1-4 --cell diagK3_straight_en
