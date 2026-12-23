#!/usr/bin/env bash
# Covers on the shard and scores, English (docs/guides/ace-cover-production-recipe.md): cs 1.0, caption jazz_swing, 8 seeds.
# As the Russian run, except --lang en --lyric-mode plain: the English covers of exp_output/ace_k3_production/scripts/sweep.sh and
# exp_output/guide_pitch_p1/scripts/sweep_en.sh used plain; scripts/music_spec/ace_lyrics.py: acute is unmeasured for English.
# K=3 as the Russian jazz; NOISE_START=2 for the seed-matched K=2 set the recipe asks of new songs (give it another CELL name).
# ACE_RESPELL="Umka=Oomka" respells the name for ACE only (run_cover_en.py); unset = the lyric as written.
# Usage: [ACE_RESPELL=...] [NOISE_START=2] covers.sh LYRICS CELL:GUIDE [CELL:GUIDE ...]   GUIDE = guides/<GUIDE>_full.json
cd /home/newub/w/vamp-interface; R=exp_output/pipeline_runs/2026-12-23-jazz-en; F=exp_output/fundamentals_acceptance
export COVER_ARCH=$PWD/$R COVER_AUDIO=$PWD/$R/audio; mkdir -p $R/audio/cover $R/results/harness; ly=$1; shift
for a in "$@"; do python3 $R/scripts/run_cover_en.py --server 192.168.87.25:8188 --guide $R/guides/${a#*:}_full.json --lyrics $ly --lang en --lyric-mode plain --caption jazz_swing --strength 1.0 --noise-start ${NOISE_START:-3} --seeds 1-8 --cell ${a%%:*}; done
for a in "$@"; do python3 $F/scripts/score.py "${a%%:*}_s*"; done
