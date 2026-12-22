#!/usr/bin/env bash
# C1: carved texture guide for the swung jazz build, then the full-length copy (as spike_thin_band/build_guides.sh)
cd /home/newub/w/vamp-interface; export PYTHONPATH=$PWD
F=exp_output/fundamentals_acceptance; T=$F/spike_carve; PY=$PWD/.venv-music/bin/python
B=$F/jazz/cover/builds/jazz_ru_a1_tr5_pexp60fixvib
n=jazz_ru_a1_tr5_pexp60fixvib_c1
$PY -m scripts.music_symbolic.guide $B $n $T/guides --acc texture
g=${n}_acc-texture
cp $T/guides/${g}_score.mid $T/guides/${g}_score_sung.mid
$PY $F/../ace_en_cover/scripts/make_guides.py $T/guides/$g.json orig $T/guides --name ${g}_full
