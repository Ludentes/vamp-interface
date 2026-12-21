#!/usr/bin/env bash
# Round 2 screen (main song, first 8 lines, cs 1.0, capA_dry, seeds 1-4):
#  H5 register: RU and EN on the G4 (t67) guides; H2 lyric form on the E4 RU guide (plain, lengthen);
#  H3 timbre: RU-singing ACE vocal (separated umka_v3_ru_plain) as timbre reference, E4 and G4 guides.
set -uo pipefail
cd /home/newub/w/vamp-interface
A=exp_output/ace_ru_cover; O=$A/guides; R="python3 $A/scripts/run_cover.py"
RU=$O/umka.v3.ru.l8.txt; EN=$O/umka.v3.en.l8.txt; REF=$A/audio/ref_v3_ru_plain_vocals.wav
$R --guide $O/v3_ru_s1_t67_orig_l8.json --lyrics $RU --lang ru --lyric-mode acute --seeds 1-4
$R --guide $O/v3_en_c1f_t67_orig_l8.json --lyrics $EN --lang en --lyric-mode plain --seeds 1-4
$R --guide $O/v3_ru_s1_orig_l8.json --lyrics $RU --lang ru --lyric-mode plain --seeds 1-4
$R --guide $O/v3_ru_s1_orig_l8.json --lyrics $RU --lang ru --lyric-mode lengthen --seeds 1-4
$R --guide $O/v3_ru_s1_t67_orig_l8.json --lyrics $RU --lang ru --lyric-mode plain --seeds 1-4
$R --guide $O/v3_ru_s1_orig_l8.json --lyrics $RU --lang ru --lyric-mode acute --timbre-ref $REF --seeds 1-4
$R --guide $O/v3_ru_s1_t67_orig_l8.json --lyrics $RU --lang ru --lyric-mode acute --timbre-ref $REF --seeds 1-4
