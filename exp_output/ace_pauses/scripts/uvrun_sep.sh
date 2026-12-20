#!/usr/bin/env bash
# Env for Demucs vocal separation (GPU). demucs 4.0.1 from PyPI; htdemucs weights fetched by demucs on first use.
exec uv run --no-project --python 3.12 --with demucs --with soundfile --with librosa --with numpy "$@"
