#!/usr/bin/env bash
# No-push twin covers: same cell (K, caption electro_swing, cs 1.0) and seed as each final pick (top 4 per language,
# so the blind A/B has 8 pairs). Usage: twin_takes.sh en|ru
cd /home/newub/w/vamp-interface
A=exp_output/electro_swing/acceptance
lang=$1
if [ $lang = en ]; then G=$A/guides/es_en_a1_t67_np_sw15_pexp100vib_acc-electro_full.json; L=data/song_spec/lyrics/umka.v3.en.txt; M=plain
  cells="3:4 3:7 2:4 3:6"
else G=$A/guides/es_ru_a1_t67_np_sw15_pexp60fixvib_acc-electro_full.json; L=data/song_spec/lyrics/umka.v3.ru.txt; M=acute
  cells="3:4 3:2 2:2 2:3"
fi
for c in $cells; do K=${c%:*} s=${c#*:}
  python3 $A/scripts/run_cover.py --guide $G --lyrics $L --lang $lang --lyric-mode $M --caption electro_swing --strength 1.0 \
    --noise-start $K --seeds $s-$s --cell twin_${lang}_k$K
done
