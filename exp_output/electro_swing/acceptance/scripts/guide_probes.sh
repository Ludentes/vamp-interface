#!/usr/bin/env bash
# Guide probes for the electro guides (EN pexp100(+vib), RU pexp60fix(+vib), tessitura 67, straight timing):
# in-note pitch motion, note fidelity (build's dry vocal), drums under the vocal, harness v1.4 on the full guide
# audio (GigaAM for RU), and the timing probe (tempo, swing ratio, push landing) on the vib guides.
set -uo pipefail
cd /home/newub/w/vamp-interface
A=exp_output/electro_swing/acceptance
R=$A/results; mkdir -p $R
E=es_en_a1_t67_pexp100 Ru=es_ru_a1_t67_pexp60fix
pm=() nf=() rows="label,audio,lang,lyrics,score"
for b in $E ${E}vib $Ru ${Ru}vib; do
  pm+=("$b=$A/builds/$b/audio/vocal_dry.wav"); nf+=("$b=$A/builds/$b")
  l=${b:3:2}
  rows+=$'\n'"guide_$b,$PWD/$A/guides/${b}_acc-electro_full_guide.flac,$l,$PWD/data/song_spec/lyrics/umka.v3.$l.txt,$PWD/$A/guides/${b}_acc-electro_full_score_sung.mid"
done
uv run --no-project --with librosa --with numpy python -I $A/probes/pitch_motion.py "${pm[@]}" > $R/guide_pitch_motion.txt 2>&1
uv run --no-project --with librosa --with numpy python -I $A/probes/note_fidelity.py $R/guide_note_fidelity.json "${nf[@]}" > $R/guide_note_fidelity.txt 2>&1
U="bash exp_output/music_symbolic/probes/uvrun.sh python -I"
$U $A/probes/drums_level.py $A/guides/${E}_acc-electro.json $A/guides/${E}vib_acc-electro.json $A/guides/${Ru}_acc-electro.json $A/guides/${Ru}vib_acc-electro.json > $R/guide_drums_level.txt 2>&1
echo "$rows" > $R/batch_guides.csv
systemd-run --user --scope -p MemoryMax=24G bash scripts/music_eval/uvrun.sh python -m scripts.music_eval.evaluate \
  --batch $R/batch_guides.csv --out-dir $R/harness_guides --no-aesthetics >> $A/logs/harness_guides.log 2>&1
for lang in en ru; do
  [ $lang = en ] && b=${E}vib d=es_en_a1 || { b=${Ru}vib; d=es_ru_a1; }
  systemd-run --user --scope -p MemoryMax=24G bash scripts/music_eval/uvrun.sh python -I $A/probes/timing_probe.py \
    $A/probes/out/timing_guide_$lang.json $d $A/guides/${b}_acc-electro_full.json "guide_$b=$A/guides/${b}_acc-electro_full_guide.flac" \
    2>&1 | grep '^guide' > $R/guide_timing_$lang.txt
done
tail -n 20 $R/guide_pitch_motion.txt $R/guide_note_fidelity.txt $R/guide_drums_level.txt $R/guide_timing_*.txt
