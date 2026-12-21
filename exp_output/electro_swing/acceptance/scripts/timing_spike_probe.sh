#!/usr/bin/env bash
# Timing probe on the EN guides (straight, swing 1.5) and every spike take. Output probes/out/timing_spike_en.json
cd /home/newub/w/vamp-interface
A=exp_output/electro_swing/acceptance
G=$A/guides/es_en_a1_t67_pexp100vib_acc-electro_full
args=("guide_straight=${G}_guide.flac" "guide_swing15=$A/guides/es_en_a1_t67_pexp100vib_acc-electro_swing15_full_guide.flac=1.5")
args+=("guide_scoreswing15=$A/guides/es_en_a1_t67_sw15_pexp100vib_acc-electro_full_guide.flac=1.5")
for f in $A/audio/cover/spike*_en_s*.flac; do t=$(basename $f _00001.flac); r=1; [[ $t == spike3* ]] && r=1.5; args+=("$t=$f=$r"); done
systemd-run --user --scope -p MemoryMax=24G bash scripts/music_eval/uvrun.sh python -I $A/probes/timing_probe.py \
  $A/probes/out/timing_spike_en.json es_en_a1 $G.json "${args[@]}" 2>&1 | grep '^[gs][up]' 
