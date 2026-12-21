#!/usr/bin/env bash
# Electro-swing acceptance run, Compose stage: staged composer on the main v3 lyrics under the electro_swing style.
# Usage: compose.sh LANG NAME [REUSE_ARTIFACTS]
# Logs (prompts, answers, violations): exp_output/electro_swing/acceptance/staged/<name>/
# Drafts: exp_output/electro_swing/acceptance/drafts/ (kept out of data/song_spec/drafts so the
# common-practice regression snapshot, which reads every git-tracked draft there, stays unchanged).
# Runs in the fixed test venv (.venv-music), not uv run --with torch.
set -uo pipefail
REPO=/home/newub/w/vamp-interface; cd "$REPO"
A=exp_output/electro_swing/acceptance
lang=$1 name=$2 reuse=${3:-}
song="A New Year song about Umka, the quiet helper of a museum that keeps the lights and the stories going for every visitor, by day and by night; form verse, chorus, verse, chorus, bridge, chorus. As an electro-swing dance track: a swing-era female jazz vocal over a four-on-the-floor beat, a house bass line, brass and piano stabs."
idea="About 122 bpm, bouncy and bright; short punchy phrases with a few pushed stressed syllables; the chorus is the hook and lifts above the verses; the bridge contrasts with both. ${IDEA:-}"
args=(--lang "$lang" --name "$name" --rounds 4 --style electro_swing --lyrics "data/song_spec/lyrics/umka.v3.$lang.txt"
      --song "$song" --idea "$idea" --drafts-dir "$A/drafts" --out-dir "$A/staged")
[ -n "$reuse" ] && args+=(--reuse "$reuse")
.venv-music/bin/python -m scripts.music_spec.staged_run "${args[@]}"
