# Electro-swing version of the main song: listening set (2026-12-21)

320 kbps MP3, metadata stripped, ffmpeg bitexact. Audio is not in git. Archive, scripts and every number:
`exp_output/electro_swing/acceptance/` (`report_render.md`, `progress.md`, `results/picks.md`, `results/mp3_set.json`).
Research doc: `docs/research/2026-12-21-electro-swing-acceptance.md`.

## How every cover was made

1. **Song.** Lyrics v3 (EN and RU) composed by the staged composer under the `electro_swing` style: G minor,
   122 bpm, 48 bars plus a 2-bar intro and outro, one melody for both languages. Pushes (a stressed syllable sung an
   eighth before beat 1 or 3 and held over it) only in the two verses: 16 in EN, 12 in RU.
2. **Guide.** Built from the score at tessitura 67 (no transposition: vocal C4 to C5, median G4), with score-level
   swing 1.5 (every second eighth of a beat delayed so the long/short ratio is 1.5; beats do not move). Guide
   voice: Awata Weak v3 with the DiffSinger pitch model plus vibrato added after the pitch load. EN uses pexp 100;
   RU uses pexp 60 with the `ru/x`, `ru/y` vowel fix (confirmed by listening). The accompaniment is the electro
   texture: bass and piano stabs from the build, plus a synthesized kick on every beat and a clap on 2 and 4, with
   the drums 6 dB under the vocal.
3. **ACE-Step 1.5 turbo cover.** The cover starts from the noised guide at step K of 8. Cover strength is 1.0. The
   caption is `electro_swing` ("electro swing, swing house, brass section, horn stabs, upright piano, vinyl
   crackle, four on the floor, sidechain, 1920s jazz vocal, 122 bpm"). EN lyrics are plain and RU lyrics carry
   acute stress marks. Seeds 1 to 8 were run at both K=2 and K=3.
4. **Ranking** (`scripts/picks.py`), in this order: no skipped lines, fewest failed validated gates, kappa at least
   0.5, fewest failed provisional checks, then note hits, then recall.

## Files

| File | Take | K | Kappa | Note hits | Recall | Ring dB | Pushes kept | Swing |
|---|---|---|---|---|---|---|---|---|
| electro_swing_en_1.mp3 | cov_en_k3_s4 | 3 | 0.503 | 0.929 | 0.873 | 8.5 | 14/16 | 1.55 |
| electro_swing_en_2.mp3 | cov_en_k3_s7 | 3 | 0.526 | 0.855 | 0.918 | 8.3 | 14/16 | 1.63 |
| electro_swing_en_3.mp3 | cov_en_k2_s4 | 2 | 0.387 | 0.704 | 0.949 | 9.7 | 13/16 | 1.59 |
| electro_swing_en_plain.mp3 | spike1_plain_en_s1 | plain ACE (no guide) | -0.06 | 0.08 | 0.361 | 8.1 | chance | 0.98 |
| electro_swing_ru_1.mp3 | cov_ru_k3_s4 | 3 | 0.524 | 0.924 | 0.891 | 7.6 | 7/12 | 1.43 |
| electro_swing_ru_2.mp3 | cov_ru_k3_s2 | 3 | 0.576 | 0.924 | 0.855 | 7.0 | 10/12 | 1.61 |
| electro_swing_ru_3.mp3 | cov_ru_k2_s2 | 2 | 0.431 | 0.835 | 0.836 | 7.5 | 10/12 | 1.66 |
| electro_swing_ru_plain.mp3 | plain_ru_s3 | plain ACE (no guide) | 0.04 | — | 0.900 | 4.4 | chance | 1.02 |

- **Plain ACE.** Uses the same caption, lyrics, bpm, key and length, with no guide and the LM audio codes on. It
  sings its own tune, and it does not swing: the caption alone does not produce swing.
- **Kappa.** The guide itself only reads 0.52 (EN) and 0.56 (RU) on this narrow, repetitive melody, where DTW
  chance is 0.50. Use note hits for melody: the share of score notes sung within 50 cents. The guides score 0.98.
- **K=2 versus K=3.** K=2 is the plan's cell. On this 122 bpm melody it loses notes (hits 0.70 to 0.87). K=3 holds
  them (0.86 to 0.93). The vocal timbre does not move toward the guide voice: MFCC distance is about 39 in both. The
  accompaniment copies more of the guide at K=3 (similarity 0.73 to 0.80 in EN, 0.74 to 0.83 in RU), so listen for
  the guide's synthetic bass and stabs in the K=3 takes.

## weak_beat_ab/: blind groove pairs (pushed vs no-push twin)

Eight forced-choice trials, `trial_01_A.mp3` / `trial_01_B.mp3` … `trial_08_*`. For each trial, listen to both
and say **which has the better groove**.

- **The pairs.** Each trial pairs one of the top 4 picks per language (EN trials use the EN picks, RU trials the RU
  picks, shuffled together) with its **no-push twin**. The twin uses the same seed, K, caption, voice settings,
  swing and accompaniment. Its guide differs only in that every pushed syllable starts on its beat (same pitch, same
  note end). In a word-internal push such as "out-SIDE", the previous syllable is held over the freed eighth
  instead of leaving a rest inside the word.
- **The excerpt.** The same 40 s for every pair: the first 40 s of the song, which covers the intro bar, verse 1 with
  its pushes, chorus 1 and the start of verse 2. Each file is gain-matched to -16 LUFS, with 0.3 s fades.
- **Sides.** The pushed take is on side A in 4 trials and on side B in 4 trials. The order is shuffled.
- **The key** is in `exp_output/electro_swing/acceptance/results/weak_beat_ab_key.md`. Keep it from the listener.
