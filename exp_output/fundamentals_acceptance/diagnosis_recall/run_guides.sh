#!/usr/bin/env bash
# Root-cause step 1: harness v1.4 on the three guides that fed ACE (CPU, so the GPU run is undisturbed).
cd /home/newub/w/vamp-interface
for s in blues:tr1 jazz:tr5 modal:tr-4; do n=${s%%:*}; t=${s##*:}
  CUDA_VISIBLE_DEVICES="" bash scripts/music_eval/uvrun.sh python -m scripts.music_eval.evaluate \
    exp_output/fundamentals_acceptance/$n/cover/guides/${n}_ru_a1_${t}_pexp60fixvib_acc-texture_full_guide.flac \
    --score exp_output/fundamentals_acceptance/$n/cover/guides/${n}_ru_a1_${t}_pexp60fixvib_acc-texture_full_score_sung.mid \
    --lyrics exp_output/fundamentals_acceptance/lyrics/umka_$n.ru.txt --lang ru --no-aesthetics --out exp_output/fundamentals_acceptance/diagnosis_recall/guide_$n.json > exp_output/fundamentals_acceptance/diagnosis_recall/guide_$n.log 2>&1
done
