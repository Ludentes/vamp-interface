---
status: live
topic: music-generation
---

# ACE cover production cell: K=2 or K=3? (2026-12-21)

Archive: `exp_output/ace_k3_production/`. It holds `report.md`, `progress.md` with the pre-registered rule (committed
in 5e595669 before any new take existed), and every script and probe. Listening set:
`exp_output/music_symbolic/finals/mp3_k3_ab/`. Audio is git-ignored.

## Question

Three earlier runs pointed to K=3 (noised-guide start at step 3 of 8) over the production K=2:
- the no-voice spike: A0 at K=3 beat K=2 on every measure, RU seeds 1-4;
- the RU guide-singer run: K=3 beat K=2 for every guide;
- the electro-swing run: K=2 lost notes at 122 bpm.

The electro-swing run also found that K=3's accompaniment copies more of the guide. Should production move to K=3 for
the main Umka songs?

## Method

- Songs, both the v3b song ("Умка, я здесь" / "Umka, I'm here"):
  - v3b_ru_c1f on the Awata pexp60fixvib guide (acute lyrics);
  - v3b_en_r1f on the Awata pexp100vib guide (plain lyrics).

  These are the adopted guides.
- Cell: cs 1.0, capA_dry, the 8 production seeds, K=2 and K=3.
- 12 takes were reused after a workflow diff (REUSE OK). 20 new takes were made on the 5090.
- Measured with harness v1.4 plus the earlier runs' probes: note hits, kappa, recall, skipped lines, ringing, in-note
  pitch motion, guide-voice distance, accompaniment similarity, buzz and clicks.
- Decision rule, per song and paired by seed:
  - note hits and recall not worse;
  - fewer skipped lines;
  - guards on ringing, validated gates and clicks;
  - plus an accompaniment-copy flag.

## Result

| song | K | note hits | recall | skipped (8 seeds) | kappa | ring dB | acc sim | buzz hf_hnr |
|---|---|---|---|---|---|---|---|---|
| RU | 2 | 0.921 | 0.868 | 16 | 0.693 | 11.2 | 0.855 | 8.07 |
| RU | 3 | **0.984** | **0.927** | **4** | 0.800 | 11.5 | 0.875 | 8.62 |
| EN | 2 | 0.922 | 0.950 | 4 | 0.698 | 10.1 | 0.852 | 9.00 |
| EN | 3 | **0.986** | 0.956 | 5 | 0.752 | 10.3 | 0.862 | 9.24 |

- **Decision by the pre-registered rule: K=2 stays.** Each song fails one condition, narrowly:
  - RU fails the clicks guard. Two K=3 takes have 4 clicks against the provisional limit of 3; in total, 16 clicks
    against 13.
  - EN fails on skipped lines, 5 against 4. All four lines skipped in seed 3 are the hook "Umka, I'm here", misheard
    by Whisper.
- **K=3 wins every melody and word measure in both songs.** Note hits are not worse on any of the 8 seeds in either
  song, and RU's bridge losses disappear (skipped lines 16 → 4).
- **K=3 copies more of the guide's accompaniment.** acc_sim is up on 8 of 8 RU seeds (+0.017) and 7 of 8 EN seeds
  (+0.011), below K=2's own seed spread (0.038). The flag is raised for both songs, so a clean pass would still have
  been "mixed".
- **metallic_buzz is not a buzz that only K=3 has.** It already fails on 13 of 16 K=2 takes.
  - K=3 adds +0.3 to +0.4 dB of hf_hnr, the size of the harness's run-to-run f0 jitter (up to 0.26 dB). The shift is
    consistent in direction (7 of 8 seeds per song).
  - Behind it, the HF band gets darker (4-8 kHz energy down on 8 of 8 seeds) and the troughs between harmonics deepen.
    There is no narrow resonance.
  - Guides (4.8 / 7.6) and plain ACE (5.4) read lower than any cover, so the covers are not copying a buzzy guide. The
    noised start makes the high band cleaner and darker, and K=3 a little more so.

## Recommendation

- Keep K=2 as the production default (the driver was not changed).
- The margin is narrow and the cost is about the accompaniment, so let the blind set decide:
  `finals/mp3_k3_ab/`, 8 trials (4 RU, 4 EN), with three questions: keep, voice less synthetic, piano more natural.
- If Q1 favours K=3, or neither Q1 nor Q3 makes a call, adopt K=3 for both songs with the usual seed ranking. Ranking
  already handles single-seed hook losses and click counts.
- If the ear prefers K=2 on Q1 or Q3, keep K=2: the accompaniment copying is audible.

## Notes

- The rule's skipped-lines condition is fragile when the baseline total is small: one misheard hook in one seed decides
  it. A future rule should count lines skipped in 2 or more seeds, or use recall alone.
- The older EN docs call v3b_en_r1f the "alt" song. The v3-lyrics main (`v3_en_c1f_t67`, G4) has no pexp guide and was
  not tested.
