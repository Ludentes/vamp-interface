#!/usr/bin/env bash
# Timing probe (swing ratio, pushes kept) on covers and plain takes, against the score-swung guide of each language.
# Usage: timing_covers.sh [TAKE_GLOB_PREFIX ...]  default: cov plain spike1_plain   (twin covers: twin)
cd /home/newub/w/vamp-interface
A=exp_output/electro_swing/acceptance
pre=("${@:-cov plain spike1_plain}"); [ $# -eq 0 ] && pre=(cov plain spike1_plain)
tag=$(IFS=_; echo "${pre[*]}")
for lang in en ru; do
  d=es_${lang}_a1
  g=$A/guides/es_${lang}_a1_t67_sw15_$([ $lang = en ] && echo pexp100vib || echo pexp60fixvib)_acc-electro_full
  args=("guide_${lang}_sw15=${g}_guide.flac=1.5")
  for p in "${pre[@]}"; do
    for f in $A/audio/cover/${p}_${lang}_*s*_00001.flac; do [ -f "$f" ] && args+=("$(basename $f _00001.flac)=$f=1.5"); done
  done
  systemd-run --user --scope -p MemoryMax=24G bash scripts/music_eval/uvrun.sh python -I $A/probes/timing_probe.py \
    $A/probes/out/timing_${tag}_$lang.json $d $g.json "${args[@]}" 2>&1 | grep -v 'it/s' > $A/results/timing_${tag}_$lang.txt
done
