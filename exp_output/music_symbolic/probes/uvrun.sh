#!/usr/bin/env bash
exec uv run --no-project --with music21 --with numpy --with pronouncing --with miditoolkit --with mido --with librosa --with soundfile --with pedalboard --with pyloudnorm --with scipy --with faster-whisper "$@"
