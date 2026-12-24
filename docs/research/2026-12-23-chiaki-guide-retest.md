---
status: live
topic: music-generation
---

# CHiAKi as the Russian guide voice: retest with noised-start covers

**Question.** Awata's terms do not allow anything sung by it, or covered from it, to be sold
(`2026-12-23-rights-check-pipeline-output.md`). CHiAKi's terms allow paid work and use as a guide, with credit. On
2026-12-21 it was left out without takes, because its guide lost words and buzzed
(`2026-12-21-guide-singers-ru.md`). Does that still matter now that covers start from a noised guide (K=3) over a carved
band?

**Answer.** By the measures, no. Covers from CHiAKi keep the words as well as covers from Awata, although the CHiAKi
guide itself is much harder to understand. **Kirill's ear, 2026-12-24: "I like CHiAKi"** (they did not say which take).

## Setup

- Song `jazz_ru_v6_hard`, transpose -3; carved band without bass; K=3, cs 1.0, acute lyrics, caption `jazz_swing`, seeds
  1-8: the recipe's settings, only the singer changed.
- `chiA`: pitch-model expression 60 + vibrato. `chiB`: the same pitch line re-rendered with tension -20, breathiness +25.
- `v6hL`: the Awata control, made again on the same computer as the CHiAKi takes (local RTX 5090; the shard was not
  reachable). It matches the shard's `v6hd` (.910 against .903, seed-matched difference 0.000).

## Results (medians of 8 seeds)

| | Awata `v6hL` | CHiAKi `chiA` | CHiAKi `chiB` |
|---|---|---|---|
| Word recall, GigaAM / Whisper | .910 / .910 | .932 / .948 | .910 / .911 |
| Skipped lines, dropouts | 0, 0 | 0, 0 | 0, 0 |
| Final «Умка» heard by both recognisers | 1 of 8 | 2 of 8 | 2 of 8 |
| Notes sung right (within 50 cents) | .941 | .917 | .948 |
| Note starts matching the score (F1, 100 ms) | .80 | .70 | .73 |
| Melody kappa | .42 | .34 | .42 |
| High-band harmonics to noise, dB | 3.5 | 7.1 | 6.3 |
| Ringing dB; clicks | 7.4; 4 | 6.6; 1 | 6.6; 2 |
| SongEval mean | 3.72 | 4.11 | 4.06 |
| Guide alone: recall GigaAM / Whisper | .90 / .88 | .67 / .73 | .72 / .64 |

- Word differences between the voices are within seed noise (sign-flip p .38 and .49 against the local control).
- «флэшки»: F2 at the vowel start is 1479-2258 Hz (`chiA`) and 1112-2194 Hz (`chiB`), against 1058-2325 Hz for Awata
  and about 2400-2550 Hz in the old soft takes. No take is back at the soft level.
- SongEval: at least half the takes of each CHiAKi arm score above Awata's best take. It is a model's opinion, and it is non-commercial.

## What it means

- The guide's own word score does not predict the cover's here. ACE gets the words from the lyrics; the guide gives it the
  notes and the timing. A guide singer should not be rejected on its own word score without takes.
- **Weak point:** note starts match the score less well in both CHiAKi arms, and already in the guides (.83 against .91).
  The likely cause is consonant timing or softer attacks; not examined. Listen for a looser strut.
- This section is about the jazz; blues and English are below.

## Blues and English (2026-12-24)

Same settings, 8 seeds each, a fresh Awata control on the same computer (`b3L`, `en2L`). Blues keeps the bass in the guide.

| Medians | Blues Awata | Blues CHiAKi plain | Blues CHiAKi softer | English Awata | English CHiAKi plain | English CHiAKi softer |
|---|---|---|---|---|---|---|
| Word recall (GigaAM for Russian, Whisper for English) | .869 | .900 | .887 | .859 | .902 | .902 |
| Skipped lines | 0 | 0 | 0 | 0 | 0 | 0 |
| Melody kappa | .48 | .30 | .30 | .48 | .46 | .46 |
| Note starts, F1 | .80 | .73 | .72 | .77 | .72 | .73 |
| High-band harmonics to noise, dB | 4.9 | 7.7 | 6.5 | 4.1 | 7.1 | 5.6 |
| SongEval mean | 4.13 | 4.15 | 4.16 | 4.00 | 4.16 | 4.13 |

- **English:** words at least as clear as Awata's (softer version better in 6 of 8 seeds, worse in none, p .03; plain p .13), melody holds.
- **Blues:** words as clear (p .66, .88), but the melody score falls. Counted note by note on seeds 1-4: 88-95 % of readable notes are right (Awata 92-98 %), but only 79-86 % of the notes
  have a readable pitch (Awata 94-97 %). So the fall is mostly weak or short voicing, with a few more wrong notes. Whether that is audible needs an ear. Cause not examined.
- Seeds are not perfectly matched between arms: see *The same seed does not give the same take* in `docs/number-guide/findings.md`.
- «Умка»/"Umka" is still often misheard in both languages with either voice.

## Listening set

`exp_output/fundamentals_acceptance/listen_2026-12-23_chiaki/`: `awata_s7` (the take Kirill already likes, `v6hd_s7`),
`chiaki_s6` (`chiA_s6`) and `chiaki_s3` (`chiB_s3`), equal loudness. The CHiAKi picks are the seeds with the best recall in
which both recognisers hear «Умка».

## If the ear agrees

Make CHiAKi the default RU guide voice in the recipe, test English and blues, then rebuild the playground's sung stems
(they play the guide voice itself, where CHiAKi's weaker words do matter). Credit line: "Guide Vocal: CHiAKi (DiffSinger)".

## Files

`exp_output/pipeline_runs/2026-12-23-jazz/`: `scripts/build_voice.sh`, `covers_local.sh`, `voice_table.py`;
`results/table_chiaki.md`, `voice_table_chiaki.md`, `hard_l_chiaki.txt`, `note_hits_chiaki.json`; takes `v6hL`, `chiA`,
`chiB`. Audio is not in git.
