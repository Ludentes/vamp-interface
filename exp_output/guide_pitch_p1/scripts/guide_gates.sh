#!/usr/bin/env bash
# Guide gates (CPU probes + the harness on the guide audio) for every arm given. Usage: guide_gates.sh ARM [ARM ...]
# ARM = pexp100 | pexp60 | pexp100vib ; the baseline (final_v3 builds, production *_full guides) is always included.
set -uo pipefail
cd /home/newub/w/vamp-interface
G=exp_output/guide_pitch_p1
pm=(); nf=(); rows="label,audio,lang,lyrics,score"
for b in v3b_en_r1f v3b_ru_c1f; do
  l=${b:4:2}; lyr=/home/newub/w/vamp-interface/data/song_spec/lyrics/umka.v3b.$l.txt
  d=$([ $l = en ] && echo ace_en_cover || echo ace_ru_cover)
  pm+=("${b}_base=exp_output/final_v3/builds/$b/audio/vocal_dry.wav"); nf+=("${b}_base=exp_output/final_v3/builds/$b")
  rows+=$'\n'"guide_${b}_base,$PWD/exp_output/$d/guides/${b}_full_guide.flac,$l,$lyr,$PWD/exp_output/$d/guides/${b}_full_score_sung.mid"
  for arm in "$@"; do
    pm+=("${b}_$arm=$G/builds/${b}_$arm/audio/vocal_dry.wav"); nf+=("${b}_$arm=$G/builds/${b}_$arm")
    rows+=$'\n'"guide_${b}_$arm,$PWD/$G/guides/${b}_${arm}_full_guide.flac,$l,$lyr,$PWD/$G/guides/${b}_${arm}_full_score_sung.mid"
  done
done
tag=$(IFS=_; echo "$*")
uv run --no-project --with librosa --with numpy python -I $G/probes/pitch_motion.py "${pm[@]}" > $G/results/guide_pitch_motion_$tag.txt 2>&1
uv run --no-project --with librosa --with numpy python -I $G/probes/note_fidelity.py $G/results/note_fidelity_$tag.json "${nf[@]}" > $G/results/note_fidelity_$tag.txt 2>&1
echo "$rows" > $G/results/batch_guides_$tag.csv
systemd-run --user --scope -p MemoryMax=24G bash scripts/music_eval/uvrun.sh python -m scripts.music_eval.evaluate \
  --batch $G/results/batch_guides_$tag.csv --out-dir $G/results/harness_guides --no-aesthetics >> $G/logs/harness_guides.log 2>&1
cat $G/results/guide_pitch_motion_$tag.txt $G/results/note_fidelity_$tag.txt
