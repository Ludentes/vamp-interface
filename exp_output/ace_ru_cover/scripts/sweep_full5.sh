#!/usr/bin/env bash
# Alt song bridge (lines 17-20 unrecognised by GigaAM in 9/11 K=2 takes): more seeds on the piano guide, and plain
# lyrics (no acute accents) on the steady guide. K=2, cs 1.0, capA_dry.
set -uo pipefail
cd /home/newub/w/vamp-interface
A=exp_output/ace_ru_cover; O=$A/guides; R="python3 $A/scripts/run_cover.py"; L=data/song_spec/lyrics
$R --guide $O/v3b_ru_c1f_acc-build.json --lyrics $L/umka.v3b.ru.txt --lang ru --lyric-mode acute --noise-start 2 --seeds 5-8
$R --guide $O/v3b_ru_c1f_full.json --lyrics $L/umka.v3b.ru.txt --lang ru --lyric-mode plain --noise-start 2 --seeds 1-8
