#!/usr/bin/env bash
# RU guide gates for the singer arms, next to the Awata pexp60fixvib guide (exp_output/guide_pitch_ru) and the
# production baseline. Adapted from exp_output/guide_pitch_ru/scripts/guide_gates.sh: CPU only (CUDA hidden, so the
# harness's Whisper / GigaAM / separation run on CPU), nice -n 15, vowel-frame note check added, Awata re-scored on
# CPU in this archive. Usage: guide_gates.sh ARM [ARM ...]   (ARM = a builds/v3b_ru_c1f_ARM dir of this archive)
set -uo pipefail
cd /home/newub/w/vamp-interface
export CUDA_VISIBLE_DEVICES=""
G=exp_output/guide_singers_ru; P=exp_output/guide_pitch_ru
b=v3b_ru_c1f; lyr=$PWD/data/song_spec/lyrics/umka.v3b.ru.txt; d=ace_ru_cover
pm=("${b}_base=exp_output/final_v3/builds/$b/audio/vocal_dry.wav" "${b}_awata_pexp60fixvib=$P/builds/${b}_pexp60fixvib/audio/vocal_dry.wav")
nf=("${b}_base=exp_output/final_v3/builds/$b" "${b}_awata_pexp60fixvib=$P/builds/${b}_pexp60fixvib")
rows="label,audio,lang,lyrics,score"$'\n'"guide_${b}_base,$PWD/exp_output/$d/guides/${b}_full_guide.flac,ru,$lyr,$PWD/exp_output/$d/guides/${b}_full_score_sung.mid"
rows+=$'\n'"guide_${b}_awata_pexp60fixvib,$PWD/$P/guides/${b}_pexp60fixvib_full_guide.flac,ru,$lyr,$PWD/$P/guides/${b}_pexp60fixvib_full_score_sung.mid"
for arm in "$@"; do
  pm+=("${b}_$arm=$G/builds/${b}_$arm/audio/vocal_dry.wav"); nf+=("${b}_$arm=$G/builds/${b}_$arm")
  rows+=$'\n'"guide_${b}_$arm,$PWD/$G/guides/${b}_${arm}_full_guide.flac,ru,$lyr,$PWD/$G/guides/${b}_${arm}_full_score_sung.mid"
done
tag=$(IFS=_; echo "$*")
UV="nice -n 15 uv run --no-project --with librosa --with numpy python -I"
$UV $G/probes/pitch_motion.py "${pm[@]}" > $G/results/guide_pitch_motion_$tag.txt 2>&1
$UV $G/probes/note_fidelity.py $G/results/note_fidelity_$tag.json "${nf[@]}" > $G/results/note_fidelity_$tag.txt 2>&1
$UV $G/probes/note_fidelity_vowels.py $G/results/note_fidelity_vowels_$tag.json ru "${nf[@]}" > $G/results/note_fidelity_vowels_$tag.txt 2>&1
cat $G/results/guide_pitch_motion_$tag.txt $G/results/note_fidelity_$tag.txt $G/results/note_fidelity_vowels_$tag.txt
[ "${NO_HARNESS:-0}" = 1 ] && exit 0
hrows="label,audio,lang,lyrics,score"
while IFS= read -r r; do l=${r%%,*}; [ "$l" = label ] && continue; [ -f $G/results/harness_guides/$l.json ] || hrows+=$'\n'"$r"; done <<< "$rows"
echo "$hrows" > $G/results/batch_guides_$tag.csv
[ "$(wc -l < $G/results/batch_guides_$tag.csv)" -gt 1 ] && systemd-run --user --scope -p MemoryMax=24G -E CUDA_VISIBLE_DEVICES= \
  nice -n 15 bash scripts/music_eval/uvrun.sh python -m scripts.music_eval.evaluate \
  --batch $G/results/batch_guides_$tag.csv --out-dir $G/results/harness_guides --no-aesthetics >> $G/logs/harness_guides.log 2>&1
python3 $G/scripts/gate_table.py "$G" "$b" base awata_pexp60fixvib "$@"
