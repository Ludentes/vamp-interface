#!/usr/bin/env bash
# Pinned environment for the music evaluation harness. Usage: bash scripts/music_eval/uvrun.sh python -m scripts.music_eval.evaluate ...
# GigaAM comes from the local clone (/home/newub/w/gigaam/src, MIT); its v4_ctc checkpoint is read from ~/.cache/gigaam.
exec uv run --no-project --python 3.12 \
  --with "numpy>=2,<2.4" --with "scipy==1.16.*" --with "librosa==0.11.*" --with "soundfile==0.13.*" \
  --with "pedalboard==0.9.*" --with "pyloudnorm==0.1.*" --with "mido==1.3.*" --with "pronouncing==0.2.*" \
  --with "faster-whisper==1.2.*" --with "torch==2.9.*" --with "torchaudio==2.9.*" \
  --with "audio-separator==0.39.*" --with "gigaam @ file:///home/newub/w/gigaam/src" \
  --with "torchcrepe==0.0.24" --with "music21==9.*" --with "pytest==8.*" "$@"
