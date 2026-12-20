#!/usr/bin/env bash
# Probe p3: render_guides.py on a real build into a scratch folder (CPU only, no ComfyUI):
#  (a) --acc build: guide length == JSON seconds, stems sliced from t_from (checked in p3_check.py);
#  (b) --acc with a typo: the guide FLAC and score MIDI are written, then main() dies on the accompaniment dict
#      lookup, leaving a JSON-less guide named NAME_acc-<typo>;
#  (c) --vibrato -30: accepted, suffix _vib-30 (negative delay = look-ahead).
set -u
A=/home/newub/w/vamp-interface/exp_output/final_v3
OUT=$A/review/probes_r2/out
mkdir -p "$OUT"
UV="uv run --no-project --with music21 --with numpy --with mido --with librosa --with soundfile python"
B=$A/builds/v3b_en_r1f
$UV $A/scripts/render_guides.py "$B" probe "$OUT" --acc build
$UV $A/scripts/render_guides.py "$B" probe "$OUT" --acc buidl; echo "exit (typo) $?"
$UV $A/scripts/render_guides.py "$B" probe "$OUT" --acc none --vibrato -30; echo "exit (neg vib) $?"
ls "$OUT"
uv run --no-project --with numpy --with soundfile python -I $A/review/probes_r2/p3_check.py "$OUT" "$B"
