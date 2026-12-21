#!/usr/bin/env bash
# metallic_buzz check: separated-vocal spectra and hf_hnr splits for seeds 1 and 5 at K=2 and K=3 per song, the two
# guides, and the plain-ACE (no guide) takes of the same song from the v3 finals. -> results/buzz_spectra.{json,png}
set -euo pipefail
cd /home/newub/w/vamp-interface
S=exp_output/ace_k3_production; F=exp_output/music_symbolic/finals
args=$(python3 - <<'PY'
import sys; sys.path.insert(0, "exp_output/ace_k3_production/scripts")
import arms as A
out = []
for song in ("RU", "EN"):
    for k in (2, 3):
        out += [f"{lab}={a}" for s, lab, a, _ in A.takes(f"{song}_K{k}") if s in (1, 5)]
    out.append(f"{song}_guide={A.SONGS[song]['guide_audio']}")
print(" ".join(out))
PY
)
bash scripts/music_eval/uvrun.sh python $S/probes/buzz_spectra.py $S/results/buzz_spectra $args \
  RU_plainACE=$F/umka_v3b_ru_plain.flac EN_plainACE=$F/umka_v3b_en_plain.flac
