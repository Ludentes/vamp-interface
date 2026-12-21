#!/usr/bin/env bash
# EN takes only (every RU arm failed the note-fidelity gate): pexp100vib (passes every pitch gate) and pexp100 (fails
# only the vibrato share), pexp60 (fails the vibrato share, movement 8.6 c), production cell K=2, plain lyrics, seeds 1-4.
cd /home/newub/w/vamp-interface
G=exp_output/guide_pitch_p1
for arm in pexp100vib pexp100 pexp60; do
  python3 $G/scripts/run_cover.py --guide $G/guides/v3b_en_r1f_${arm}_full.json --lyrics data/song_spec/lyrics/umka.v3b.en.txt \
    --lang en --lyric-mode plain --caption capA_dry --strength 1.0 --noise-start 2 --seeds 1-4
done
