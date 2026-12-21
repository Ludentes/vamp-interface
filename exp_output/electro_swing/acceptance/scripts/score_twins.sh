#!/usr/bin/env bash
# Score the no-push twin covers like the others (harness v1.4, note hits, timing incl. the twin guides themselves).
cd /home/newub/w/vamp-interface
A=exp_output/electro_swing/acceptance
python3 $A/scripts/score.py 'twin_*'
bash $A/scripts/note_hits.sh 'twin_*' note_hits_twin > /dev/null
bash $A/scripts/timing_covers.sh twin
for lang in en ru; do
  v=$([ $lang = en ] && echo pexp100vib || echo pexp60fixvib)
  systemd-run --user --scope -p MemoryMax=24G bash scripts/music_eval/uvrun.sh python -I $A/probes/timing_probe.py \
    $A/probes/out/timing_twin_guide_$lang.json es_${lang}_a1 $A/guides/es_${lang}_a1_t67_sw15_${v}_acc-electro_full.json \
    "guide_${lang}_np_sw15=$A/guides/es_${lang}_a1_t67_np_sw15_${v}_acc-electro_full_guide.flac=1.5" 2>&1 | grep '^guide'
done
