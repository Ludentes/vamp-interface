#!/usr/bin/env bash
cd /home/newub/w/vamp-interface; export PYTHONPATH=$PWD
F=exp_output/fundamentals_acceptance; T=$F/spike_carve_bass; PY=$PWD/.venv-music/bin/python
B=$F/jazz/cover/builds/jazz_ru_a1_tr5_pexp60fixvib
for m in d1 d2; do
  n=jazz_ru_a1_tr5_pexp60fixvib_$m
  CB_MODE=$m $PY $T/scripts/carve_bass_guide.py $B $n $T/guides --acc texture
  g=${n}_acc-texture
  cp $T/guides/${g}_score.mid $T/guides/${g}_score_sung.mid
  $PY $F/../ace_en_cover/scripts/make_guides.py $T/guides/$g.json orig $T/guides --name ${g}_full
done
