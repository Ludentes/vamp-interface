#!/usr/bin/env bash
# Python env for scoring (faster-whisper + librosa), no project install. WHISPER_DEVICE=cuda borrows CUDA-12
# cuBLAS/cuDNN-9 libs read-only from an existing venv on this PC (ctranslate2 wheels need CUDA 12; the ComfyUI
# venv has CUDA 13).
L=/home/newub/w/shawl-lab-t8/.venv/lib/python3.12/site-packages/nvidia
export LD_LIBRARY_PATH=$L/cublas/lib:$L/cudnn/lib:${LD_LIBRARY_PATH:-}
exec uv run --no-project --with numpy --with librosa --with soundfile --with faster-whisper --with scipy "$@"
