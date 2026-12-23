set -euo pipefail
cd /home/newub/w/vamp-interface; export PYTHONPATH=$PWD; F=exp_output/fundamentals_acceptance; T=$F/spike_gap_band; PY=$PWD/.venv-music/bin/python
n=jazz_ru_a1_tr5_pexp60fixvib; B=$T/builds/$n
$PY $T/scripts/make_comp_stem.py
$PY -m scripts.music_symbolic.guide $B v $T/guides --acc none
$PY $T/scripts/gap_guide.py $B g $T/guides --acc texture
CB_MODE=d2 $PY $T/scripts/carve_bass_guide.py $B d $T/guides --acc texture
for g in v_acc-none g_acc-texture d_acc-texture; do cp $T/guides/${g}_score.mid $T/guides/${g}_score_sung.mid
 $PY exp_output/ace_en_cover/scripts/make_guides.py $T/guides/$g.json orig $T/guides --name ${g}_full; done
