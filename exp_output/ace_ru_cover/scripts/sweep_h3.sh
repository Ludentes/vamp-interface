#!/usr/bin/env bash
# Round 3 screen (register floor; main song, first 8 lines, cs 1.0, seeds 1-4, acute):
#  low-voice caption (capA_dry_low) on the E4 and G4 RU guides; ACE language tag "en" with the RU lyrics (E4).
set -uo pipefail
cd /home/newub/w/vamp-interface
A=exp_output/ace_ru_cover; O=$A/guides; R="python3 $A/scripts/run_cover.py"
RU=$O/umka.v3.ru.l8.txt
$R --guide $O/v3_ru_s1_orig_l8.json --lyrics $RU --lang ru --lyric-mode acute --caption capA_dry_low --seeds 1-4
$R --guide $O/v3_ru_s1_t67_orig_l8.json --lyrics $RU --lang ru --lyric-mode acute --caption capA_dry_low --seeds 1-4
$R --guide $O/v3_ru_s1_orig_l8.json --lyrics $RU --lang ru --ace-lang en --lyric-mode acute --seeds 1-4
$R --guide $O/v3_ru_s1_orig_l8.json --lyrics $RU --lang ru --ace-lang en --lyric-mode plain --seeds 1-4
