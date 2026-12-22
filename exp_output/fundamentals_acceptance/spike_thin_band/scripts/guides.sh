#!/usr/bin/env bash
# Harness v1.4 on each new guide (CPU).
cd /home/newub/w/vamp-interface; F=exp_output/fundamentals_acceptance; T=$F/spike_thin_band
for m in b1 b2 b3; do g=$T/guides/jazz_ru_a1_tr5_pexp60fixvib_${m}_acc-texture_full
 bash scripts/music_eval/uvrun.sh python -m scripts.music_eval.evaluate ${g}_guide.flac --score ${g}_score_sung.mid \
  --lyrics $F/lyrics/umka_jazz.ru.txt --lang ru --no-aesthetics --out $T/results/guide_$m.json > $T/logs/guide_$m.log 2>&1
done
g=$T/guides/blues_ru_a1_tr1_pexp60fixvib_acc-none_full
bash scripts/music_eval/uvrun.sh python -m scripts.music_eval.evaluate ${g}_guide.flac --score ${g}_score_sung.mid \
  --lyrics $F/lyrics/umka_blues.ru.txt --lang ru --no-aesthetics --out $T/results/guide_blues_none.json > $T/logs/guide_blues_none.log 2>&1
