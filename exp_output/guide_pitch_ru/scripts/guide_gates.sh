#!/usr/bin/env bash
# RU guide gates (CPU probes + the music_eval harness v1.4 on the guide audio) for every arm given, plus the RU baseline
# (final_v3 build, production ace_ru_cover *_full guide). Adapted from exp_output/guide_pitch_p1/scripts/guide_gates.sh
# (RU only, this archive). Usage: guide_gates.sh ARM [ARM ...]     ARM = pexp100fix | pexp60fix | pexp100fixvib
set -uo pipefail
cd /home/newub/w/vamp-interface
G=exp_output/guide_pitch_ru
b=v3b_ru_c1f; lyr=$PWD/data/song_spec/lyrics/umka.v3b.ru.txt; d=ace_ru_cover
pm=("${b}_base=exp_output/final_v3/builds/$b/audio/vocal_dry.wav"); nf=("${b}_base=exp_output/final_v3/builds/$b")
rows="label,audio,lang,lyrics,score"$'\n'"guide_${b}_base,$PWD/exp_output/$d/guides/${b}_full_guide.flac,ru,$lyr,$PWD/exp_output/$d/guides/${b}_full_score_sung.mid"
for arm in "$@"; do
  pm+=("${b}_$arm=$G/builds/${b}_$arm/audio/vocal_dry.wav"); nf+=("${b}_$arm=$G/builds/${b}_$arm")
  rows+=$'\n'"guide_${b}_$arm,$PWD/$G/guides/${b}_${arm}_full_guide.flac,ru,$lyr,$PWD/$G/guides/${b}_${arm}_full_score_sung.mid"
done
tag=$(IFS=_; echo "$*")
uv run --no-project --with librosa --with numpy python -I $G/probes/pitch_motion.py "${pm[@]}" > $G/results/guide_pitch_motion_$tag.txt 2>&1
uv run --no-project --with librosa --with numpy python -I $G/probes/note_fidelity.py $G/results/note_fidelity_$tag.json "${nf[@]}" > $G/results/note_fidelity_$tag.txt 2>&1
cat $G/results/guide_pitch_motion_$tag.txt $G/results/note_fidelity_$tag.txt
[ "${NO_HARNESS:-0}" = 1 ] && exit 0
# harness rows not yet scored only
hrows="label,audio,lang,lyrics,score"
while IFS= read -r r; do l=${r%%,*}; [ "$l" = label ] && continue; [ -f $G/results/harness_guides/$l.json ] || hrows+=$'\n'"$r"; done <<< "$rows"
echo "$hrows" > $G/results/batch_guides_$tag.csv
[ "$(wc -l < $G/results/batch_guides_$tag.csv)" -gt 1 ] && systemd-run --user --scope -p MemoryMax=24G bash scripts/music_eval/uvrun.sh python -m scripts.music_eval.evaluate \
  --batch $G/results/batch_guides_$tag.csv --out-dir $G/results/harness_guides --no-aesthetics >> $G/logs/harness_guides.log 2>&1
python3 - "$G" "$b" base "$@" <<'PY'
import json, sys
from pathlib import Path
G, b, arms = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
for a in arms:
    p = G / f"results/harness_guides/guide_{b}_{a}.json"
    if not p.exists():
        print(a, "no harness json"); continue
    j = json.loads(p.read_text()); i = j["dims"]["intelligibility"]
    print(f"guide {a:16s} gigaam word_recall {i['word_recall']:.3f} cer {i['cer']:.3f} kappa {j['dims']['melody']['dtw_kappa']:.3f}")
PY
