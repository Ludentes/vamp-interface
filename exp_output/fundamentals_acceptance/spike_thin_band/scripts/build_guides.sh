#!/usr/bin/env bash
# thin-band guides for the swung jazz build (b1 bass+kit, b2 kit only, b3 full band -12 dB), then the full-length copy
cd /home/newub/w/vamp-interface; export PYTHONPATH=$PWD
F=exp_output/fundamentals_acceptance; T=$F/spike_thin_band; PY=$PWD/.venv-music/bin/python
B=$F/jazz/cover/builds/jazz_ru_a1_tr5_pexp60fixvib
for m in b1 b2 b3; do
  n=jazz_ru_a1_tr5_pexp60fixvib_$m
  THIN_MODE=$m $PY $T/scripts/thin_guide.py $B $n $T/guides --acc texture
  g=${n}_acc-texture
  cp $T/guides/${g}_score.mid $T/guides/${g}_score_sung.mid
  $PY $F/../ace_en_cover/scripts/make_guides.py $T/guides/$g.json orig $T/guides --name ${g}_full
done
