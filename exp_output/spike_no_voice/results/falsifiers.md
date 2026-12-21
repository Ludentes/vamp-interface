# CPU falsifiers (adversarial review), 2026-12-21

Run before any GPU arm, as the revised spec asks. Scripts in `probes/`; raw outputs next to this file.

## Falsifier 2: do the codes alias at 6 and 12 semitones in the song? (idea 2)

`probes/shift_prep.py` (librosa pitch_shift of ace_direct's `ru_orig`, RU s1 8-line Awata guide, first 40 s),
`probes/shift_encode.py` (ace_direct's encoder on CPU: ACE VAE + tokenizer from the AIO checkpoint),
`probes/shift_compare.py` -> `shift_codes.md`. Sung frames (156 of 200), agreement with the unshifted guide.

| pair | exact | all digits | d0 | d2 | d1,3,4,5 | d0+d2 joint |
|---|---|---|---|---|---|---|
| pitch-shift -12 | 0.000 | 0.257 | 0.36 | 0.20 | 0.25 | 0.08 |
| pitch-shift -6 | 0.000 | 0.319 | 0.55 | 0.35 | 0.25 | 0.21 |
| pitch-shift -2 | 0.000 | 0.271 | 0.23 | 0.22 | 0.29 | 0.02 |
| pitch-shift -1 | 0.000 | 0.308 | 0.36 | 0.49 | 0.25 | 0.09 |
| pitch-shift +1 | 0.000 | 0.284 | 0.29 | 0.44 | 0.25 | 0.06 |
| pitch-shift +2 | 0.000 | 0.213 | 0.18 | 0.17 | 0.23 | 0.01 |
| pitch-shift +6 | 0.000 | 0.378 | 0.63 | 0.68 | 0.24 | 0.44 |
| pitch-shift +12 | 0.000 | 0.370 | 0.59 | 0.62 | 0.25 | 0.40 |
| +3 re-rendered | 0.000 | 0.170 | 0.03 | 0.08 | 0.23 | 0.01 |
| delayed 80 ms (ceiling) | 0.000 | 0.363 | 0.60 | 0.71 | 0.22 | 0.42 |
| shifted 5 s (floor) | 0.000 | 0.271 | 0.20 | 0.30 | 0.28 | 0.05 |

Reading:
- **Upward, the alias holds in the song.** +6 and +12 keep d0, d2 and the joint d0+d2 at the 80 ms-delay level (joint
  0.44 / 0.40 vs 0.42), and the all-digit agreement too (0.378 / 0.370 vs 0.363); +-1, +-2 are at the floor
  (joint 0.01-0.09). To the tokenizer our line sung a tritone or an octave higher looks as close as our own line
  delayed by 80 ms. The review's kill condition ("+-12 as low as +3") is not met for upward shifts.
- **Downward it does not hold:** -12 joint 0.08 (floor), -6 0.21 (between). The aliasing is asymmetric.
- That fits ACE's RU K=0 errors, which are all upward (+5/+6, +12), and the review's point stands as well: the
  codes *permit* the upward move, a register prior (language- and context-dependent) *chooses* it. Both, not either.
- Limits: librosa shifts move the formants with the pitch (a +12 shift is a chipmunk voice); one clip, 40 s.
  The texture digits stay at the floor for every shift (0.24-0.25), as for the delay, so "the other four digits do not
  carry this song's pitch" holds here; on the clean scales they do (review), so this is a mix effect.

## Falsifier 3: can a d0+d2 mask pin the melody? (idea 4, pitch-limited LM codes)

`probes/mask_candidates.py` -> `mask_candidates.md`. For each sung 200 ms frame of the RU main song score (706
frames, MIDI 55-69), the notes in MIDI 55-72 whose modal digits on ace_direct's clean chromatic scales equal the score
note's.

| scale source | digits | median set | frames with >= 3 notes | frames with a +-1 neighbour | frames with the octave |
|---|---|---|---|---|---|
| sine | d0+d2 | 1 | 0.00 | 0.00 | 0.00 |
| saw | d0+d2 | 3 | 0.58 | 0.39 | 0.08 |
| vowel | d0+d2 | 4 | 0.77 | 0.58 | 0.50 |
| any | all 6 | 1 | 0.00 | 0.00 | 0.00 |

Reading: for the voice-like source (vowel) a d0+d2 mask admits a median 4 notes, a semitone neighbour in 58 % of
frames and the octave in 50 %; for saw 3 notes and 39 %. Only a pure sine is unique. **The review's kill condition is
met: a d0+d2 mask cannot pin the melody; drop route 2 (pitch-limited LM codes) before writing a node.** The full
6-digit code is unique per note on every source, so pitch is in the full code; a mask would have to fix all six digits,
i.e. dictate the code, which is a score-to-code mapper, not a mask.

## Falsifier 1: does the flat line ride the codes? (idea 1)

Not finished on CPU: `probes/k_motion.py` needs the separated vocal of each K=0/K=1/K=3 take, none of which is in the
separation cache (only the K=2 takes are), and separating on CPU under today's machine load ran at about 5 min per
chunk, ~1.8 h per take (log `logs/k_motion.log`). Stopped; it reruns with GPU separation first thing after "GPU free"
(about 10 s per take), before the arms.

Already known (same metric):

| audio | in-note std cents, median | held notes with vibrato |
|---|---|---|
| flat Awata guide vocal (final_v3 v3b_ru_c1f) | 2.9 | 0.00 |
| pexp60fixvib guide vocal (A0's) | 11.5 | 0.39 |
| flat guide, K=2 takes s1-s4 (ANCHOR) | 5.2 / 5.9 / 5.0 / 4.5 | 0.11-0.23 (share>0.5) |
| pexp60fixvib, K=2 takes s1-s4 (A0) | 9.7 / 11.7 / 9.1 / 9.4 | see take_pitch_motion.txt |

Decision rule (before seeing K=0): if flat-guide K=0 takes are at about 5 c like K=2, the flat line enters through
the codes and idea 1 is wrong for the cue the listener named; if K=0 is near ACE's plain 13-17 c, the start carries it.
