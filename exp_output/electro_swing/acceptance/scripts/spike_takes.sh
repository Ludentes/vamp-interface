#!/usr/bin/env bash
# Timing spike takes (EN, seeds 1-4): arm 1 plain ACE (electro_swing caption, no guide), arm 2 cover of the straight
# guide, arm 3 cover of the swing-1.5 retimed guide (if it exists). Production cover cell: K=2, cs 1.0.
cd /home/newub/w/vamp-interface
A=exp_output/electro_swing/acceptance
G=$A/guides/es_en_a1_t67_pexp100vib_acc-electro_full.json
L=data/song_spec/lyrics/umka.v3.en.txt
python3 $A/scripts/run_cover.py --plain --guide $G --lyrics $L --lang en --lyric-mode plain --caption electro_swing --seeds 1-4 \
  --cell spike1_plain_en
python3 $A/scripts/run_cover.py --guide $G --lyrics $L --lang en --lyric-mode plain --caption electro_swing --strength 1.0 \
  --noise-start 2 --seeds 1-4 --cell spike2_straight_en
S=$A/guides/es_en_a1_t67_pexp100vib_acc-electro_swing15_full.json
[ -f $S ] && python3 $A/scripts/run_cover.py --guide $S --lyrics $L --lang en --lyric-mode plain --caption electro_swing \
  --strength 1.0 --noise-start 2 --seeds 1-4 --cell spike3_swing15_en
# arm 3b (added after the throwaway retime damaged the vocal): score-level swing 1.5 guide (scripts/swing_tempo.py)
S=$A/guides/es_en_a1_t67_sw15_pexp100vib_acc-electro_full.json
[ -f $S ] && python3 $A/scripts/run_cover.py --guide $S --lyrics $L --lang en --lyric-mode plain --caption electro_swing \
  --strength 1.0 --noise-start 2 --seeds 1-4 --cell spike3b_scoreswing15_en
