#!/usr/bin/env bash
# Noised-guide start K=2 with a piano accompaniment in the guide (render_guides.py --acc build: the build's own
# Salamander piano stem instead of the synthetic arpeggio; breath-free score MIDI; main song now has a 1-bar intro).
# Both RU songs, cs 1.0, acute, capA_dry, seeds 1-4.
set -uo pipefail
cd /home/newub/w/vamp-interface
A=exp_output/ace_ru_cover; O=$A/guides; R="python3 $A/scripts/run_cover.py"; L=data/song_spec/lyrics
$R --guide $O/v3_ru_s1_acc-build.json --lyrics $L/umka.v3.ru.txt --lang ru --lyric-mode acute --noise-start 2 --seeds 1-4
$R --guide $O/v3b_ru_c1f_acc-build.json --lyrics $L/umka.v3b.ru.txt --lang ru --lyric-mode acute --noise-start 2 --seeds 1-4
