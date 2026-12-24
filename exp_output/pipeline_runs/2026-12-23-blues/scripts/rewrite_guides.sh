#!/usr/bin/env bash
# Guides for the rewrite test (docs/research/2026-12-24-rewrite-lost-words.md): controls = the old CHiAKi builds with full-length
# guides (no new singing), then the new words with the same voice and settings. One build at a time: they share the singing engine.
set -euo pipefail
REPO=/home/newub/w/vamp-interface; cd $REPO; export PYTHONPATH=$REPO; PY=$REPO/.venv-music/bin/python
B=exp_output/pipeline_runs/2026-12-23-blues; E=exp_output/pipeline_runs/2026-12-23-jazz-en; C=exp_output/guide_singers_ru/scripts/cfg_chi_pexp60.json
full() { cp $1/guides/${2}_score.mid $1/guides/${2}_score_sung.mid; $PY exp_output/ace_en_cover/scripts/make_guides.py $1/guides/$2.json orig $1/guides --name ${2}_full; }
$PY $B/scripts/fullband_guide.py $B/builds/blues_ru_v3_hard_chiA blues_ru_v3_len_f $B/guides --acc texture; full $B blues_ru_v3_len_f_acc-texture
$PY $E/scripts/nobass_guide.py $E/builds/jazz_en_v2_chiA jazz_en_v2_len_d $E/guides --acc texture; full $E jazz_en_v2_len_d_acc-texture
echo "CONTROLS $(date +%T)"
[ "${1:-}" = controls ] && exit 0
bash $B/scripts/build_voice.sh blues_ru_v4 0 "CHiAKi v1.8.1" $C
for v in v3 v3b; do bash $E/scripts/build_voice.sh jazz_en_$v -3 "CHiAKi v1.8.1" $C; done
echo "DONE $(date +%T)"
