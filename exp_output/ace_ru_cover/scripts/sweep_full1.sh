#!/usr/bin/env bash
# Full-song round 1 (the 8-line excerpt does not reproduce the RU failure: excerpt RU kappa 0.455 = EN 0.474).
# Both RU songs, E4 guides (copies with breath-free score MIDI), cs 1.0, acute, seeds 1-4:
#   baseline capA_dry; ACE language tag "en" (excerpt: recall 0.83 vs 0.76); low-voice caption capA_dry_low.
set -uo pipefail
cd /home/newub/w/vamp-interface
A=exp_output/ace_ru_cover; O=$A/guides; R="python3 $A/scripts/run_cover.py"; L=data/song_spec/lyrics
for s in "v3_ru_s1_full umka.v3.ru.txt" "v3b_ru_c1f_full umka.v3b.ru.txt"; do set -- $s
  $R --guide $O/$1.json --lyrics $L/$2 --lang ru --lyric-mode acute --seeds 1-4
  $R --guide $O/$1.json --lyrics $L/$2 --lang ru --ace-lang en --lyric-mode acute --seeds 1-4
  $R --guide $O/$1.json --lyrics $L/$2 --lang ru --lyric-mode acute --caption capA_dry_low --seeds 1-4
done
