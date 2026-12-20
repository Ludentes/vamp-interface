#!/usr/bin/env bash
# Lay out a fetched A/B round for ab_eval.py and master every RVC output with postprocess.py.
# Usage: ab_prepare.sh <ab_dir>   (ab_dir holds raw/out/rvc_<lang>_<input>_<setting>/ and <lang>/clean/)
# The instrumental for every arm is the run's MelBand instrumental, so arms differ only in the vocal.
set -euo pipefail
AB=$(realpath "$1"); HERE=$(dirname "$(realpath "$0")"); BASE=$(realpath "$HERE/../../exp_output/music_pipeline_shard")
declare -A RUN=([en]="$BASE/run2_en" [ru]="$BASE/run3_ru")
for l in en ru; do
  mkdir -p "$AB/$l/rvc" "$AB/$l/master"
  for d in "$AB"/raw/out/rvc_${l}_*; do
    name=${d##*/rvc_${l}_}                       # <input>_<setting>
    f=$(ls "$d"/*.flac | head -1)
    cp "$f" "$AB/$l/rvc/${name}_00001.flac"
  done
  orig=$(ls "${RUN[$l]}"/12_2_vocals_*.flac | grep -v repaired | sort | tail -1)
  clean=$(ls "$AB/$l/clean/"*"(noreverb)"*.flac)
  python3 -c 'import json,sys; json.dump({"orig":sys.argv[1],"clean":sys.argv[2]}, open(sys.argv[3],"w"), indent=1)' \
    "$orig" "$clean" "$AB/$l/inputs.json"
  for f in "$AB/$l/rvc/"*.flac; do
    tag=$(basename "$f" _00001.flac)
    (cd "$HERE" && uv run -q --with pedalboard --with soundfile --with numpy --with pyloudnorm python -I postprocess.py \
      "${RUN[$l]}" --tag "$tag" --rvc "$f" --out-dir "$AB/$l/master" > /dev/null)
    echo "mastered $l $tag"
  done
done
