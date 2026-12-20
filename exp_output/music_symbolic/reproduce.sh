#!/usr/bin/env bash
# Rebuild the four songs of the symbolic route end to end (CPU only; ~5 min per song, most of it Whisper QC).
# Installs live outside the repo (see report.md, "Installs"): OpenUtau @3e6360b2 + .NET 10 + CHiAKi v1.8.1,
# Pianist Transformer @747df2d1 (.venv), sfizz @8f58bd97, Salamander V3 SFZ @3382bf94, faster-whisper
# large-v3-turbo (deepdml/faster-whisper-large-v3-turbo-ct2) in the HF cache.
# Pianist Transformer samples (seed 0, temperature 1.0): the rubato is reproducible only with the same torch build
# and thread count. QC failures do not stop the loop; each song's exit code is printed.
set -uo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
cd "$REPO"
export CUDA_VISIBLE_DEVICES=""
UV=(uv run --no-project --with music21 --with numpy --with pronouncing --with miditoolkit --with mido
    --with librosa --with soundfile --with pedalboard --with pyloudnorm --with scipy --with faster-whisper)
# v2 (2026-12-21): umka_v2 drafts (no named people). The v1 builds (yue2/ru_s5, yue2/en_s5, staged/ru_S3,
# staged/en_S2, old key rule, Freeverb) are kept as <song>_v1; rebuild one with
#   --tessitura none --reverb freeverb --vocal-over-piano-lu 6 --voice-config v1
# (--tessitura none also selects the v1 left-hand voicing; --voice-config v1, or any config file such as {}, drops
# the default tension -20). Checked note for note on the score stage: tests/music_symbolic/test_review_v2_defaults.py.
for d in umka_v2/ru_s5 umka_v2/en_s5 umka_v2/ru_S3 umka_v2/en_S2; do
    name=$(basename "$d")
    "${UV[@]}" python -m scripts.music_symbolic.build "data/song_spec/drafts/$d.abc" \
        --out "exp_output/music_symbolic/$name" > "exp_output/music_symbolic/$name.build.log" 2>&1
    echo "$name exit=$?"
done
"${UV[@]}" python -m scripts.music_symbolic.collect exp_output/music_symbolic
