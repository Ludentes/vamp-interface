#!/usr/bin/env bash
# Harness v1.4 on each arm's guide audio (CPU), as diagnosis_recall/run_guides.sh did.
cd /home/newub/w/vamp-interface; F=exp_output/fundamentals_acceptance; SP=$F/spike_jazz_words
while read name audio score lyr; do
 CUDA_VISIBLE_DEVICES="" bash scripts/music_eval/uvrun.sh python -m scripts.music_eval.evaluate $audio --score $score \
  --lyrics $F/lyrics/umka_jazz.ru.txt --lang ru --no-aesthetics --out $SP/results/guide_$name.json > $SP/logs/guide_$name.log 2>&1
done <<L
a1 $SP/guides/jazz_ru_a1_tr5_pexp60fixvib_acc-none_full_guide.flac $SP/guides/jazz_ru_a1_tr5_pexp60fixvib_acc-none_full_score_sung.mid
a2 $SP/straight/guides/jazz_ru_a1_tr5_pexp60fixvib_acc-texture_full_guide.flac $SP/straight/guides/jazz_ru_a1_tr5_pexp60fixvib_acc-texture_full_score_sung.mid
a3 $SP/guides_straight/jazz_ru_a1_tr5_pexp60fixvib_acc-none_full_guide.flac $SP/guides_straight/jazz_ru_a1_tr5_pexp60fixvib_acc-none_full_score_sung.mid
L
