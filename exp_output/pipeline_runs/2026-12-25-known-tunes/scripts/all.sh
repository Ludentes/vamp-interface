#!/usr/bin/env bash
# Builds one at a time (the singer program crashes in parallel), then covers and scores. Settings: docs/guides/ace-cover-production-recipe.md.
set -euo pipefail
cd /home/newub/w/vamp-interface; R=exp_output/pipeline_runs/2026-12-25-known-tunes; T="python3 scripts/timed.py --log $R/logs/timings.jsonl --step"; C=exp_output/guide_singers_ru/scripts/cfg_chi_pexp60.json
for n in korob ode auld; do
  [ -f $R/guides/${n}_v_acc-none_full.json ] || $T voice_$n -- bash $R/scripts/build_$([ $n = korob ] && echo ru || echo en).sh $n 0 "CHiAKi v1.8.1" $C
  $T chords_$n -- .venv-music/bin/python $R/scripts/hold_guide.py $n
done
export COVER_ARCH=$PWD/$R COVER_AUDIO=$PWD/$R/audio
systemd-run --user --unit=ace-known -p MemoryMax=32G --working-directory=/home/newub/w/ComfyUI /home/newub/w/ComfyUI/.venv/bin/python main.py --listen 127.0.0.1 --port 8244 --cache-none --output-directory $PWD/$R/audio --disable-auto-launch
trap 'systemctl --user stop ace-known' EXIT
for i in $(seq 60); do curl -s -m 2 127.0.0.1:8244/system_stats >/dev/null && break; sleep 1; done
for n in korob ode auld; do
  if [ $n = korob ]; then L="ru --lyric-mode acute"; f=korob.ru; else L="en --lyric-mode plain"; f=$n.en; fi
  for c in pop rock; do $T covers8_${n}_$c -- python3 $R/scripts/cover.py --server 127.0.0.1:8244 --guide $R/guides/${n}_h.json --lyrics $R/lyrics/$f.txt --lang $L --caption $c --jitter off --noise-start 3 --strength 1.0 --seeds 1-8 --cell ${n}_$c; done
done
systemctl --user stop ace-known; trap - EXIT
for n in korob ode auld; do $T checks16_$n -- python3 exp_output/fundamentals_acceptance/scripts/score.py "${n}_*"; done
echo ALL_DONE
