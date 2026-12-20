#!/usr/bin/env bash
# Reproduce the ACE-Step 1.5 AAS validation on this PC (RTX 5090). Run from the repo root.
set -euo pipefail
REPO=$(pwd)
COMFY=/home/newub/w/ComfyUI
A=$REPO/exp_output/ace_aas

# 1. Weights (Comfy-Org/ACE-Step-1.5 @ 371bb168), sha256 must be 67b0f43a...1252bc
if [ ! -f $COMFY/models/checkpoints/ace_step_1.5_turbo_aio.safetensors ]; then
  curl -L -C - --retry 5 -o $COMFY/models/checkpoints/ace_step_1.5_turbo_aio.safetensors \
    https://huggingface.co/Comfy-Org/ACE-Step-1.5/resolve/371bb1680f8c88d8c1083f6ffb6330d3d55bff76/checkpoints/ace_step_1.5_turbo_aio.safetensors
fi
echo "67b0f43aa5c51c840bd0228e6a935d8ff416ec87e5df2fc0637da17a561252bc  $COMFY/models/checkpoints/ace_step_1.5_turbo_aio.safetensors" | sha256sum -c

# 2. Node: the repo copy is the source of truth for review; install it into ComfyUI
mkdir -p $COMFY/custom_nodes/ace_lyric_coverage
cp $REPO/comfyui/custom_nodes/ace_lyric_coverage/__init__.py $COMFY/custom_nodes/ace_lyric_coverage/__init__.py

# 3. Offline checks
$COMFY/.venv/bin/python $A/scripts/test_port_equivalence.py
systemd-run --user --scope -q -p MemoryMax=32G $COMFY/.venv/bin/python $A/scripts/probe_capture.py

# 4. Memory-capped ComfyUI on port 8199, audio into exp_output/ace_aas/audio
systemd-run --user --unit=ace-aas-comfy -p MemoryMax=32G --working-directory=$COMFY \
  $COMFY/.venv/bin/python main.py --listen 127.0.0.1 --port 8199 --cache-none \
  --output-directory $A/audio --disable-auto-launch
until curl -sf http://127.0.0.1:8199/object_info/AceStepLyricCoverage >/dev/null; do sleep 2; done

# 5. Generate + score 2 lyric sets x 2 languages x 16 seeds
python3 $A/scripts/run_generation.py --server 127.0.0.1:8199 --seeds 101-116
python3 $A/scripts/probe_noise_seed.py --server 127.0.0.1:8199
systemctl --user stop ace-aas-comfy

# 6. Whisper reference: openai/whisper-large-v3 @ 06f233fe via transformers in the ComfyUI venv
#    (transcribe.py is the faster-whisper alternative; not used: its CUDA wheels were too slow to fetch)
hf download openai/whisper-large-v3 model.safetensors --revision 06f233fe06e710322aca913c1bc4249a0d71fce1
hf download openai/whisper-large-v3 --revision 06f233fe06e710322aca913c1bc4249a0d71fce1 --include "*.json" "*.txt"
systemd-run --user --scope -q -p MemoryMax=32G $COMFY/.venv/bin/python $A/scripts/transcribe_hf.py \
  --audio $A/audio/songs --out $A/whisper

# 7. Agreement analysis
$COMFY/.venv/bin/python $A/scripts/analyze.py --model large-v3
