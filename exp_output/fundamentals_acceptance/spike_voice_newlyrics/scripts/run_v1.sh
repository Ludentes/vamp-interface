#!/usr/bin/env bash
# V1: A1 voice-only guide (spike_jazz_words, acc-none, acute, K=3, cs 1.0) with data/song_spec lyrics. Usage: run_v1.sh SEEDS
cd /home/newub/w/vamp-interface
F=exp_output/fundamentals_acceptance; SP=$F/spike_voice_newlyrics; J=$F/spike_jazz_words
export COVER_ARCH=$PWD/$SP COVER_AUDIO=$PWD/$SP/audio
mkdir -p $SP/audio/cover $SP/logs
python3 $J/scripts/run_cover_spike.py --guide $J/guides/jazz_ru_a1_tr5_pexp60fixvib_acc-none_full.json \
  --lyrics data/song_spec/lyrics/umka_jazz.ru.txt --lang ru --lyric-mode acute \
  --caption jazz_swing --strength 1.0 --noise-start 3 --seeds $1 --cell v1_k3 >> $SP/logs/covers.log 2>&1
mv /home/newub/w/ComfyUI/output/cover/v1_k3_s*_00001.flac $SP/audio/cover/ 2>/dev/null
