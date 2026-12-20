#!/usr/bin/env bash
# Usage: run_batch.sh SPECFILE  -- each line: SONG NAME SHIFT DRAFT|- CONFIG_JSON (config may be omitted)
cd /home/newub/w/vamp-interface
while read -r song name shift draft cfg; do
  [[ "$draft" == "-" ]] && draft=""
  [[ -z "$song" || "$song" == \#* ]] && continue
  if [[ -f exp_output/music_symbolic/ru_diction/runs/$song/$name/variant.json ]]; then echo "skip $song $name"; continue; fi
  bash exp_output/music_symbolic/probes/uvrun.sh python exp_output/music_symbolic/ru_diction/probes/variant.py "$song" "$name" --shift "$shift" --config "${cfg:-{\}}" ${draft:+--draft "$draft"} 2>&1 | tail -2
done < "$1"
