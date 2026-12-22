#!/usr/bin/env bash
# Usage: run_chain.sh CELL SWITCH SEEDS [--control]   voice guide = A1 acc-none full (V1's), band guide = D2 acc-texture full.
# K=3, cs 1.0, acute, jazz_swing caption, data/song_spec lyrics (all as spike_voice_newlyrics/run_v1.sh).
cd /home/newub/w/vamp-interface
F=exp_output/fundamentals_acceptance; SP=$F/spike_combine; J=$F/spike_jazz_words
export COVER_ARCH=$PWD/$SP COVER_AUDIO=$PWD/$SP/audio
mkdir -p $SP/audio/cover $SP/logs
.venv-music/bin/python $SP/scripts/run_cover_chain.py --guide $J/guides/jazz_ru_a1_tr5_pexp60fixvib_acc-none_full.json \
  --band-guide $F/spike_carve_bass/guides/jazz_ru_a1_tr5_pexp60fixvib_d2_acc-texture_full.json --switch $2 $4 \
  --lyrics data/song_spec/lyrics/umka_jazz.ru.txt --lang ru --lyric-mode acute \
  --caption jazz_swing --strength 1.0 --noise-start 3 --seeds $3 --cell $1 >> $SP/logs/covers.log 2>&1
mv /home/newub/w/ComfyUI/output/cover/${1}_s*_00001.flac $SP/audio/cover/ 2>/dev/null
