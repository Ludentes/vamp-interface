#!/usr/bin/env bash
# Staged composer runs for the v3 (main) and v3b (alt) Umka lyrics. Usage: compose.sh VERSION LANG NAME [REUSE_ARTIFACTS]
# Logs: exp_output/final_v3/staged/<name>/ (prompts, answers, violations); drafts: data/song_spec/drafts/umka_<version>/
set -uo pipefail
REPO=/home/newub/w/vamp-interface; cd "$REPO"
ver=$1 lang=$2 name=$3 reuse=${4:-}
case $ver in
  v3)  song="A gentle New Year song about Umka, the quiet helper of a museum that keeps the lights and the stories going for every visitor, by day and by night; form verse, chorus, verse, chorus, bridge, chorus. In the style of a Chopin nocturne for intimate female voice and solo piano." ;;
  v3b) song="A gentle New Year song in which a small museum screen answers Umka through the night ('Umka, I'm here'); form verse, chorus, verse, chorus, bridge, chorus, the chorus a short call (one bar) and a longer answer. In the style of a Chopin nocturne for intimate female voice and solo piano." ;;
esac
idea="Unhurried, about 60-72 bpm; the chorus lifts above the verses and the bridge contrasts with both. ${IDEA:-}"
args=(--lang "$lang" --name "$name" --rounds 4 --lyrics "data/song_spec/lyrics/umka.$ver.$lang.txt" --song "$song"
      --idea "$idea" --drafts-dir "data/song_spec/drafts/umka_$ver" --out-dir exp_output/final_v3/staged)
[ -n "$reuse" ] && args+=(--reuse "$reuse")
uv run --no-project --with pronouncing --with numpy python -m scripts.music_spec.staged_run "${args[@]}"
