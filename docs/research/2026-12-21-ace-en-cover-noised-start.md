---
status: live
topic: music-generation
---

# The noised-guide start on the English Umka songs

Spike archive: `exp_output/ace_en_cover/` (full report `report.md`, log `progress.md`, reproduce commands, every
script and probe). Follows `2026-12-21-ace-ru-cover-noised-start.md`, which found that starting ACE's sampler
from the noised guide at step 2 of 8 makes Russian covers keep our melody.

## Result

The same setting fixes English. Full songs, plain lyrics, capA_dry, cs 1.0, 8 seeds per cell, medians, kappa
against the breath-free MIDI:

| song, guide | kappa K=0 → K=2 | recall K=0 → K=2 | ringing (gate 12 dB) |
|---|---|---|---|
| main, E4 steady | 0.46 → 0.82 | 0.91 → 0.95 | 13.6 (fails) |
| main, E4 piano | 0.46 → 0.86 | 0.91 → 0.95 | 14.0 (fails) |
| main, G4 steady | (0.58 in final_v3) → 0.83 | → 0.93 | 9.8 |
| alt, E4 steady | 0.60 → 0.85 | 0.80 → 0.95 | 12.2 (3 of 8 under) |

- Cause and fix are the same as in Russian: low notes were moved up; at K=2 they are hit 0.81–0.98 of the time
  (main D4 0.15 → 0.90, alt C4 0.10 → 0.88).
- Ringing follows the sung height, not the method: this voice rings at E4 on the main song whatever K is, and the
  K=0 baseline already rang 14.1 dB. On the G4 guide it does not, and K=2 removes the G4 guide's old fault (lost
  opening lines: first vocal 12.3 → 7.5 s, longest gap 9.4 → 0.5 s).
- The alt song is the opposite: E4 is best, G4 rings 15.6 dB. Its only "skipped" lines on the E4 steady guide are
  the 1-bar hook "Umka, I'm here", which is fully voiced and mostly on our tune; probably Whisper misses (no second
  English ASR to confirm).
- Copy check: similarity to the guide rises by 0.03–0.05 (as in Russian), far from a copy; the vocal timbre moves
  toward the synthetic guide voice only on the alt piano guide (`umka_v3b_en_cover_fix_3`).
- None of the six picks fails a validated gate. Remaining provisional failures: the main song's quiet start
  (−5 to −6 dB) and buzz in most K=2 takes (not investigated).

## Recommended settings

`run_cover.py --noise-start 2 --strength 1.0 --caption capA_dry --lyric-mode plain --lang en --seeds 1-8`, then
`score.py` and `picks.py`. Main song: the G4 guide `v3_en_c1f_t67`. Alt song: the E4 steady guide `v3b_en_r1f`.

One setting serves both languages except the main song's guide height (RU E4, EN G4), forced only by the ringing
gate. Russian main song on G4 with K=2 is untested; four seeds would show whether one guide fits both.

## Listening

MP3s: `exp_output/music_symbolic/finals/mp3_en_fix/` (three main, three alt). Listen for ringing, the alt hook
words, an Awata-like voice or the synthetic arpeggio, and the quiet main-song opening.
