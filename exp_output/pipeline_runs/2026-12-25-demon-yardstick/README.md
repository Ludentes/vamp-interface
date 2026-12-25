# DEMON as a yardstick: does a Russian song keep its words and tune? (2026-12-25)

Kirill: "Yes, install DEMON and test a Russian song. But we don't want to use it. We want to build something better based on our own research."

**DEMON is only measured here.** It lives outside this repository (`~/w/yardsticks/DEMON`, commit a1b3e006). Its code is AGPL: nothing is copied into our code. The small test program that calls it stays there too (`~/w/yardsticks/russian_song.py`).

**Question:** at our settings, do the words and tune of the Russian blues survive in DEMON as well as in our chain?

Song: `bl_new` (101 s, `2026-12-23-blues`). Control: the eight finished takes in `2026-12-24-rewrite`, same guide, lyrics, caption, seeds, same scoring.

| Cell | Settings | Why |
|---|---|---|
| `dm_match` | 5 steps from step 3 of 8 (`steps=5, denoise=0.625`), shift 3, their correction (DCW) off, no timbre example | the same recipe as ours; differences come from the program only |
| `dm_dcw` | same, DCW on (their default) | the correction alone |
| `dm_own` | 8 steps at the same `denoise`, DCW on, timbre taken from the guide | close to how their examples use it |

**Answers fixed before the run** (medians over eight takes; "as well" = words within 0.05 and notes within 0.05 of our control):
1. Both survive in `dm_match`: their speed is a fair target for our own program.
2. Only the tune survives: find what they lose in the words before taking any idea about singing.
3. Neither: their engine is a yardstick for instrumental music only.
4. Could not find out (does not install, does not run, or the control does not repeat).

Also measured: time per take after warm-up, card memory. Not tested here: listening, live change of controls.

## Result (2026-12-25)

Medians of eight takes, range in brackets:

| Measure | control bl_new | dm_match | dm_dcw | dm_own |
|---|---|---|---|---|
| words | 0.962 (0.949 to 0.987) | 0.981 (0.899 to 1) | 0.987 (0.911 to 1) | 0.974 (0.937 to 1) |
| words (Whisper) | 0.962 (0.924 to 0.987) | 0.968 (0.937 to 1) | 0.943 (0.911 to 1) | 0.968 (0.861 to 1) |
| notes | 0.857 (0.802 to 0.905) | 0.794 (0.77 to 0.825) | 0.806 (0.776 to 0.841) | 0.825 (0.778 to 0.873) |
| tune starts | 0.735 (0.717 to 0.746) | 0.733 (0.701 to 0.745) | 0.722 (0.713 to 0.752) | 0.728 (0.696 to 0.736) |
| SongEval | 4.12 (4.03 to 4.24) | 4.09 (4.06 to 4.17) | 4.11 (4.06 to 4.19) | 4.15 (4.03 to 4.22) |
| AudioBox PQ | 8.49 (8.47 to 8.5) | 8.45 (8.4 to 8.46) | 8.46 (8.45 to 8.48) | 8.46 (8.44 to 8.47) |
| skipped lines, sum | 0 | 0 | 0 | 0 |
| repeated lines, sum | 0 | 0 | 0 | 0 |
| clicks | 6.5 (3 to 16) | 6 (3 to 15) | 5.5 (2 to 10) | 4.5 (1 to 10) |
| clipped | 0 (0 to 109) | 0 (0 to 0) | 0 (0 to 1) | 3.5 (0 to 81) |
| buzz dB | 9.01 (8.16 to 9.68) | 12.9 (12.2 to 13.8) | 12.1 (11.7 to 13.1) | 12.3 (11.4 to 12.8) |
| ringing dB | 7.35 (6.69 to 8.44) | 6.89 (5.52 to 9.12) | 6.65 (5.22 to 8.62) | 6.49 (5.05 to 8.06) |
| reverb ms | 138 (105 to 185) | 132 (97.3 to 155) | 132 (89.8 to 157) | 69.8 (49.9 to 115) |

Seed by seed: `results/paired.txt`. Table script: `scripts/table.py`.

**None of the four answers fits; I had not listed "the words survive, the tune a little less".** At our recipe (`dm_match`):

- **Words: as well as ours** (0.98 against 0.96, no line skipped or repeated).
- **Tune: just outside the limit fixed before the run.** 79 % of notes right against 86 %; the limit was 5 points, the gap is 6. Still above our own gate of 75 %. With 8 steps and the guide as timbre example (`dm_own`) the gap is 3 points, inside the limit.
- **Our "buzz" number is about 3-4 dB worse** in all three cells. That number has not followed the ear before, so it needs a listen, not a conclusion.
- **Their correction (DCW)** changes nothing clearly here.
- **Same recipe is not the same program:** takes with the same seed resemble ours more than takes with another seed do (wave likeness about 0.68 against 0.47, three seeds), but are not equal. Not searched why.

**Speed, a 101 s song, model loaded, after the first take:** 0.31 s to generate and 0.40 s to decode, about **0.7 s against our 4.0 s**. No compiled engine was needed. Card memory at most 8.1 GB as counted by the program. Loading and preparing once: about 13 s.
Our 4.0 s includes writing the job through ComfyUI and reopening the model each time; theirs does not. So the gain is mostly from staying loaded, not from a better generator. That split is inferred, our chain was not timed in parts.

Checking the takes is now the slow part: 24 takes in 407 s, 17 s each.

**First try failed, my mistake:** the test program kept memory for training, filled the card and stopped at the first decode (`logs/eager_try1_oom.log`). One line fixed it.

One song, one language, one guide, no listening. Live change of controls was not tested.
