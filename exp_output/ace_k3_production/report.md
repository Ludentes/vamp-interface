# ace_k3_production: should the cover production cell move from K=2 to K=3?

Run 2026-12-21, Kirill approved the GPU time. Log: `progress.md`, which holds the decision rule, committed in
5e595669 before any new take existed. Doc: `docs/research/2026-12-21-ace-k3-production.md`. Audio, AAS JSONs and
logs are git-ignored.

## Outcome

- **By the pre-registered rule, K=2 stays.** Each song fails one condition, narrowly, on one or two seeds:
  - RU fails the clicks guard. Two K=3 takes have 4 clicks against the provisional limit of 3, while no K=2 take
    fails it; in total, 16 clicks at K=3 against 13 at K=2.
  - EN fails the skipped-lines condition, with 5 skipped lines against 4. Seed 3 loses the hook line "Umka, I'm
    here" four times (Whisper hears 1 of its 3 words); every other EN K=3 seed skips 0 or 1 line.
- **On every melody and word measure, K=3 is better in both songs:**
  - Note hits: RU 0.921 → 0.984, EN 0.922 → 0.986; not worse on any of the 8 seeds in either song.
  - Recall: RU 0.868 → 0.927, EN 0.950 → 0.956.
  - RU skipped lines: 16 → 4. The bridge-loss seeds (s1, s7: lines 16-20) are gone.
  - Kappa: RU 0.693 → 0.800, EN 0.698 → 0.752.
  - Ringing stays under the 12 dB gate (RU 11.5, EN 10.3).
- **K=3 copies more of the guide's synthetic accompaniment, in both songs.**
  - acc_sim rises on 8 of 8 RU seeds (median +0.017) and 7 of 8 EN seeds (+0.011), with the eighth unchanged.
  - The flag is raised for both songs. So even without the two narrow failures, the rule would have given "mixed",
    not "K=3 wins".
  - Size: a plain ACE take with no guide scores 0.77 (RU) and 0.82 (EN) against the same guides; K=2 covers score
    0.85. The K=3 step is a fifth (RU) to a third (EN) of that gap again.
- **metallic_buzz is a small, real shift in the spectrum, not a buzz that only K=3 has.** It fails on 13 of 16 K=2
  takes too. K=3 adds +0.44 dB (RU) and +0.30 dB (EN) of hf_hnr, higher on 7 of 8 seeds in each song. What changes
  is less air between the harmonics: the 4-8 kHz energy drops on 8 of 8 seeds in both songs (-1.7 / -0.8 dB), the
  troughs between harmonics deepen, the harmonic peaks stay the same, and no narrow peak appears. The guides read
  4.8 (RU) and 7.6 (EN), and plain ACE reads 5.4-5.6, so the covers do not copy a buzzy guide. The noised start
  itself makes the high band cleaner and darker; K=3 does a little more of that.
- **Recommendation:** keep K=2 as the production default. Have the blind A/B set below heard. If the ear prefers K=3
  on Q1, or calls no difference, K=3 is worth adopting for both songs with seed ranking: the ranking already removes
  single-seed hook losses and click counts. The production driver was not changed.

## Results (8 seeds per arm, medians)

`results/k_table.md` (`scripts/summarize.py`), decision details `results/decision.json`.

| arm | note hits (min-max) | kappa | recall | skipped s1-s8 | ring dB | hf_hnr dB | in-note c / vib | guide-voice dist | acc sim | failed checks (takes) |
|---|---|---|---|---|---|---|---|---|---|---|
| RU_K2 | 0.921 (0.845-0.980) | 0.693 | 0.868 | 5,1,1,0,1,1,6,1 | 11.2 | 8.07 | 10.4 / 0.36 | 29.8 | 0.855 | buzz 5, ringing 2, start_level 3 |
| RU_K3 | 0.984 (0.958-1.000) | 0.800 | 0.927 | 1,1,1,1,0,0,0,0 | 11.5 | 8.62 | 11.3 / 0.34 | 30.9 | 0.875 | buzz 7, ringing 2, start_level 2, clicks 2 |
| EN_K2 | 0.922 (0.856-0.977) | 0.698 | 0.950 | 0,0,1,0,0,0,1,2 | 10.1 | 9.00 | 13.9 / 0.41 | 30.1 | 0.852 | buzz 8, start_level 5 |
| EN_K3 | 0.986 (0.972-1.000) | 0.752 | 0.956 | 0,0,4,0,1,0,0,0 | 10.3 | 9.24 | 15.1 / 0.38 | 31.9 | 0.862 | buzz 8, start_level 3 |

Columns:
- Recall is GigaAM for RU and Whisper for EN (harness v1.4).
- Note hits: the share of score notes whose median f0 lies within 50 c (`probes/take_note_hits.py`).
- Guide-voice dist: MFCC distance from the separated take vocal to its own guide's vocal (`probes/guide_leak.py`).
- acc sim: the separated accompaniment against the guide's.

Pitch motion stays at ACE's natural level (RU 10-11 c, EN 14-15 c). The vocal moves slightly *away* from the guide
voice at K=3 (+1.1 and +1.8).

### Rule check (pre-registered)

| condition | RU | EN |
|---|---|---|
| 1. hits: median K3 >= K2 - 0.01 and not worse (d >= -0.02) in >= 5/8 seeds | pass (0.984 vs 0.921; 8/8) | pass (0.986 vs 0.922; 8/8) |
| 2. recall: median K3 >= K2 - 0.02 and d >= -0.03 in >= 5/8 | pass (0.927 vs 0.868; 7/8) | pass (0.956 vs 0.950; 7/8) |
| 3. skipped lines total K3 < K2 (or K2 <= 2 and K3 <= K2 + 1) | pass (4 vs 16) | **fail (5 vs 4)** |
| 4. guards: ring < 12 dB; gate-failing takes <= K2 + 1; clicks failures <= K2 + 1 | **fail (clicks 2 vs 0)**; ring 11.5; gate-failing 2 vs 2 | pass (10.3; 0 vs 0; 0 vs 0) |
| accompaniment flag (d(acc_sim) > 0 in >= 7/8 seeds) | raised (8/8, +0.017) | raised (7/8, +0.011) |
| song result | not adopted | not adopted |

Outcome by the rule: **K=2 stays** (K=3 passes for neither song).

### What the two failures are (examined after the verdict, does not change it)

- RU clicks per take: K=2 0,1,3,1,1,1,2,1 (total 13), K=3 1,1,2,4,2,2,4,0 (total 16). The clicks check is provisional
  (LPC-residual detector, limit 3); the two failures are 4-click takes. They need to be heard before anyone calls them
  a regression.
- EN skipped lines (`results/skipped_lines.md`): K=3 s3 marks lines 4, 6, 20 and 22 as skipped, which are all the
  hook "Umka, I'm here" (Whisper coverage 1/3 each). Seed 5 misses line 4 once. At K=2, line 20 is skipped in 2 seeds.
  This is the alt-hook recognition problem already noted in `2026-12-21-ace-en-cover-noised-start.md`, and it is
  one seed's problem.

## metallic_buzz

Sources:
- `results/buzz_paired.txt`: all 32 takes;
- `results/buzz_spectra.{json,png}` (`scripts/buzz.sh`, `probes/buzz_spectra.py`): seeds 1 and 5 at K=2 and K=3,
  both guides, and the plain-ACE v3b takes from the v3 finals.

| | RU K2 | RU K3 | EN K2 | EN K3 | RU guide | EN guide | RU plain ACE | EN plain ACE |
|---|---|---|---|---|---|---|---|---|
| hf_hnr dB, all 8 seeds (median) | 8.07 | 8.62 | 9.00 | 9.24 | 4.8 | 7.6 | 5.4 | 5.4 |
| takes over 8.0 | 5/8 | 7/8 | 8/8 | 8/8 | - | - | - | - |
| 4-8 kHz vs 0.3-4 kHz energy, dB (median) | -23.1 | -24.8 | -24.3 | -25.1 | -29.1 | -29.9 | -26.2 | -28.1 |

- Paired by seed, K=3 adds hf_hnr +0.44 dB (RU) and +0.30 dB (EN), higher on 7 of 8 seeds in each song. The HF
  energy falls on 8 of 8 seeds (-1.7 and -0.8 dB). Across the 32 takes, hf_hnr and HF energy correlate at r = -0.55.
- Comb profile (right panel of the PNG; `buzz_spectra.json` `comb_db`, mean of the 4 outermost phase bins):
  - the harmonic peaks are about the same height in every cover (+4.5 to +4.8 dB);
  - the troughs between harmonics are deeper in the covers (-4.3 to -6.4 dB) than in plain ACE (-3.7) or the RU
    guide (-2.9);
  - K=3 is 0.4-1.1 dB deeper than K=2 on the same seed (RU s1 -5.6 vs -4.9, s5 -5.4 vs -4.3; EN s1 -6.4 vs -6.0,
    s5 -5.9 vs -5.5).

  No narrow resonance appears, and peak ringing does not move.
- Splitting frames by in-note pitch motion: steady frames read 0.6-3.4 dB higher than moving ones in every file. This
  is the detector's known vibrato blind spot. K=3 has slightly *more* in-note motion (RU 10.4 → 11.3 c, EN 13.9 →
  15.1 c), which would lower hf_hnr, so motion does not explain the K=3 rise. Within steady frames alone, K=3 is
  still higher on 3 of the 4 pairs checked.
- Measurement jitter: the harness's f0 (torchcrepe) is not bit-stable between runs. The same take's hf_hnr moved by up
  to 0.26 dB between the harness and two probe runs (RU_K2_s1: 8.07 / 8.31 / 8.33; EN_K3_s1: 9.73 / 9.59 / 9.69;
  RU_K3_s1: 8.59 / 8.59 / 8.58). The K=3 shift (+0.3 to +0.4 dB) is therefore about the size of the per-take noise.
  It rests on its direction (7 of 8 seeds in each song) and on the f0-independent HF energy drop (8 of 8), not on
  any one take.
- Reading:
  - The covers' high band is cleaner and darker than plain ACE: less breath and noise between the harmonics. That is
    what the detector flags. It is not taken from the guide: both guides read lower than the covers.
  - K=3 moves a little further in the same direction, so the "fails on every K=3 take" claim is mostly a threshold
    effect: K=2 already sits around 8.0, and K=3 pushes the borderline takes over it.
  - It is a real spectral difference, not a detector bug. Whether it is audible as buzz or as "less air" is the
    listening question; it is not a K=3-only defect.

## Accompaniment copying

- acc_sim K3 - K2 per seed:
  - RU: +0.007, +0.012, +0.018, +0.017, +0.035, +0.047, +0.016, +0.013;
  - EN: +0.015, +0.010, +0.007, +0.011, 0.000, +0.033, +0.011, +0.004.
- K=2's seed-to-seed spread is 0.038, so a single take does not show the shift, but its direction is consistent.
- Reference: plain ACE with no guide scores acc_sim 0.772 (RU) and 0.816 (EN) against the same guides
  (`results/guide_leak_ref.json`). Those plain takes are not time-aligned with the guide, so this is only a loose
  floor.
- This matches the electro-swing run (K=3 copies more of the guide's synthetic bass and stabs). On this song the
  guide's backing is the steady synthetic arpeggio, so the question for the ear is whether K=3's piano sounds more
  like that backing track (Q3 below).

## Listening (open)

`exp_output/music_symbolic/finals/mp3_k3_ab/` (`scripts/make_listening.py`, `.venv-music`).
- 8 blind forced-choice trials, K=3 against K=2 on the same seed: 4 RU (seeds 1, 4, 6, 8) and 4 EN (seeds 2, 6, 7, 8).
- Excerpts are the same 40 s on both sides: P1 is 3-43 s, P2 is 54-94 s.
- -18 LUFS, 320 kbps, metadata stripped; order and sides drawn with `random.Random(20261221)`.
- Three questions:
  - Q1: which to keep;
  - Q2: which voice sounds less synthetic;
  - Q3: which piano sounds more natural.
- Fill in `answers.md`. The key is in `results/listen_key.md`; keep it from the listener.
- Score with `python3 exp_output/ace_k3_production/scripts/score_listening.py`, which writes `results/listening.md`.
  Pass at 7 of 8.
- I cannot listen.

How the answers map:
- Q1 K=3 >= 7/8: adopt K=3 for both songs, ranking seeds as now.
- Q1 no call and Q3 no call: adopt K=3. The ear finds no cost, and the measures favour it.
- Q1 or Q3 K=2 >= 7/8: keep K=2. The accompaniment copying is audible.

## Setup

- Songs:
  - v3b_ru_c1f: Awata pexp60fixvib guide, acute lyrics;
  - v3b_en_r1f: Awata pexp100vib guide, plain lyrics.

  These are the adopted guides. Both songs are the v3b song ("Умка, я здесь" / "Umka, I'm here"). The older EN docs
  call v3b_en_r1f the "alt" song and the v3-lyrics `v3_en_c1f_t67` the "main"; that song has no pexp guide.
- Cell: cs 1.0, capA_dry, seeds 1-8, ACE-Step 1.5 turbo, 8 euler steps, harness v1.4, unchanged since d84534ff.
- Driver: `scripts/run_cover.py` (port 8246, own staging subfolder), identical to the production cover workflow.
- Reused takes (`probes/workflow_check.py` → `results/workflow_check.txt`, REUSE OK; the only diffs are the staging
  path, the output prefix and the AAS path):
  - RU K=2 s1-4 (guide_pitch_ru);
  - RU K=3 s1-4 (spike_no_voice A0K3);
  - EN K=2 s1-4 (guide_pitch_p1).

  For guide_pitch_ru the staged guide copy had been cleaned up. Its guide file was written at 05:48, before those
  takes (06:39), and the driver stages the current source, so the takes used the same file.
- 20 new takes at 5-12 s each on the 5090, from ComfyUI on 8246 (systemd-run MemoryMax=32G, --cache-none), stopped
  afterwards.

## Reproduce

```
A=exp_output/ace_k3_production
python3 $A/probes/workflow_check.py > $A/results/workflow_check.txt
cd /home/newub/w/ComfyUI && systemd-run --user --scope -p MemoryMax=32G --unit=ace-k3-production-comfy .venv/bin/python \
  main.py --listen 127.0.0.1 --port 8246 --cache-none --output-directory /home/newub/w/vamp-interface/$A/audio
bash $A/scripts/sweep.sh
python3 $A/scripts/score.py '*'
bash $A/scripts/measure.sh
python3 $A/scripts/summarize.py
python3 $A/probes/skipped_lines.py > $A/results/skipped_lines.md
bash $A/scripts/buzz.sh
bash scripts/music_eval/uvrun.sh python $A/probes/guide_leak.py $A/results/leak_rows_ref.csv $A/results/guide_leak_ref.json
.venv-music/bin/python -I $A/scripts/make_listening.py
```

To save time, `take_note_hits.json` came from a parallel run of the same probe command; `measure.sh`'s identical run
was stopped.

## Limits

- One song pair. The rule's skipped-line condition is fragile when the baseline total is small (EN K2 = 4): one
  misheard hook in one seed flips it.
- Clicks and buzz are provisional detectors.
- acc_sim is a frame-cosine of log-mel spectra; it cannot say which instrument is copied.

## Kept outside commits

- Audio: 20 takes in `audio/cover/`, 16 listening MP3s in `finals/mp3_k3_ab/`.
- AAS JSONs: `aas/`, 207 MB.
- Logs (`logs/*.log`, globally ignored).
- ComfyUI staging copies in `~/w/ComfyUI/input/ace_k3_production/`.
- Harness separation-cache entries in `exp_output/music_eval/cache/sep/`.

All of these can be regenerated with the commands above.
