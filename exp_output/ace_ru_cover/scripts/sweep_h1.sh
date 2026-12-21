#!/usr/bin/env bash
# H1 screen: main song, first 8 lines, cs 1.0, capA_dry, seeds 1-4. Guide leads: Awata RU (orig), synthetic "la",
# flute, sine; the EN Awata guide audio with the RU lyrics; EN control (EN guide + EN lyrics); floor (cs 0).
set -uo pipefail
cd /home/newub/w/vamp-interface
A=exp_output/ace_ru_cover; O=$A/guides; R="python3 $A/scripts/run_cover.py"
RU=$O/umka.v3.ru.l8.txt; EN=$O/umka.v3.en.l8.txt
for k in orig la flute sine; do $R --guide $O/v3_ru_s1_${k}_l8.json --lyrics $RU --lang ru --lyric-mode acute --seeds 1-4; done
$R --guide $O/v3_en_c1_orig_l8.json --lyrics $RU --lang ru --lyric-mode acute --seeds 1-4
$R --guide $O/v3_en_c1_orig_l8.json --lyrics $EN --lang en --lyric-mode plain --seeds 1-4
$R --guide $O/v3_ru_s1_orig_l8.json --lyrics $RU --lang ru --lyric-mode acute --strength 0.0 --seeds 1-4
