#!/usr/bin/env bash
# Candidate builds with Awata Weak v3 (mode 5_mature) instead of CHiAKi, same v2 pipeline otherwise.
# Awata lives in an evaluation OpenUtau data dir (xdg-data-cand), not installed in the main one.
set -uo pipefail
REPO=/home/newub/w/vamp-interface; cd "$REPO"
while kill -0 "$(cat exp_output/music_symbolic/ru_diction/probes/rebuild.pid)" 2>/dev/null; do sleep 30; done
export CUDA_VISIBLE_DEVICES="" OU_XDG_DATA=/home/newub/w/openutau/xdg-data-cand
CFG=exp_output/music_symbolic/ru_diction/probes/awata_mature.json
echo '{"singer": "Awata Weak v3", "note_exp": {"clr": 4}, "curves": {}}' > "$CFG"
for s in ru_s5 en_s5; do
  bash exp_output/music_symbolic/probes/uvrun.sh python -m scripts.music_symbolic.build \
    "data/song_spec/drafts/umka_v2/$s.abc" --out "exp_output/music_symbolic/${s}_awata" --voice-config "$CFG" \
    > "exp_output/music_symbolic/${s}_awata.build.log" 2>&1
  echo "$s exit=$?"
done
