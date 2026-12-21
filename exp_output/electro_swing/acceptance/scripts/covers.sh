#!/usr/bin/env bash
# Covers on the spike's chosen guide (score-level swing 1.5, pexp voice, tessitura 67, electro accompaniment):
# electro_swing caption, cover strength 1.0, seeds 1-8, at the plan's noised start K=2 and at K=3 (added after the
# diagnostic cell diagK3 showed K=2 loses notes on this 122 bpm melody). EN plain lyrics; RU acute lyrics.
cd /home/newub/w/vamp-interface
A=exp_output/electro_swing/acceptance
for K in 2 3; do
  python3 $A/scripts/run_cover.py --guide $A/guides/es_en_a1_t67_sw15_pexp100vib_acc-electro_full.json \
    --lyrics data/song_spec/lyrics/umka.v3.en.txt --lang en --lyric-mode plain --caption electro_swing --strength 1.0 \
    --noise-start $K --seeds 1-8 --cell cov_en_k$K
  python3 $A/scripts/run_cover.py --guide $A/guides/es_ru_a1_t67_sw15_pexp60fixvib_acc-electro_full.json \
    --lyrics data/song_spec/lyrics/umka.v3.ru.txt --lang ru --lyric-mode acute --caption electro_swing --strength 1.0 \
    --noise-start $K --seeds 1-8 --cell cov_ru_k$K
done
# plain-ACE baselines (no guide) for the MP3 set, both languages, seeds 1-4 (EN seeds reuse spike1)
python3 $A/scripts/run_cover.py --plain --guide $A/guides/es_ru_a1_t67_sw15_pexp60fixvib_acc-electro_full.json \
  --lyrics data/song_spec/lyrics/umka.v3.ru.txt --lang ru --lyric-mode acute --caption electro_swing --seeds 1-4 --cell plain_ru
