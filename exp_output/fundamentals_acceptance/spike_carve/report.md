# Spike: carved band guide on jazz (2026-12-22)

Answer: **(c) words improve over B3 (0.637) but stay under 0.70; swing not kept.** In substance the carve is no better than
B3 (0.647 vs 0.637 is inside seed spread), so read it as close to (d) for words, and (b)-failed for swing.

C1 = `guide.py <jazz build> ... --acc texture` with the new carve default and gate (commit 55f26a40), `_full` copy via make_guides.py
orig. Gate passed. Clearance (voice minus band on sung 200 ms windows): 300-3400 Hz median +20.08 dB (p10 +13.97, 0.4% under 6 dB);
3-8 kHz median +14.70 dB (p10 +11.81, 1.7% under 6 dB), as the math doc predicted (+14.7). Guide itself: recall 0.818, 0 skipped,
mix swing probe 1.389 (the carve keeps the guide's swing).

## Answers against the pre-registration
- Words kept (median recall >= 0.70 and median skipped 0): **no**. Median recall 0.647 (GigaAM; range 0.50-0.75; Whisper median 0.534);
  median skipped 0 (per-seed 0,3,0,0,0,2,0,1). Two seeds are at 0.705 and 0.75, so single takes pass; the median does not.
- Swing kept (cover mix probe >= 1.30): **no**. Median 1.15 (per seed 1.15 x5, 1.26, 1.39, 1.49); baseline 1.45, vocal-only 1.08, B3 1.26.
  Vocal swing (separated, score-guided measure 2): median 1.046 (0.95-1.13), vs baseline-with-band 1.16, A1 1.17, A3 0.85,
  guide dry vocal 1.43 (score 1.46). The singing lost its swing here too, slightly below the earlier arms.
- (c) literally: 0.647 > 0.637 and < 0.70.

## Per-take table (K=3, seeds 1-8)
| | s1 | s2 | s3 | s4 | s5 | s6 | s7 | s8 | median |
|---|---|---|---|---|---|---|---|---|---|
| recall (GigaAM) | 0.636 | 0.545 | 0.75 | 0.636 | 0.705 | 0.5 | 0.705 | 0.659 | 0.647 |
| recall (Whisper) | 0.705 | 0.523 | 0.364 | 0.432 | 0.818 | 0.545 | 0.477 | 0.614 | 0.534 |
| skipped lines | 0 | 3 | 0 | 0 | 0 | 2 | 0 | 1 | 0 |
| kappa | 0.765 | 0.811 | 0.798 | 0.692 | 0.802 | 0.717 | 0.793 | 0.789 | 0.791 |
| ACE aas coverage | 0.901 | 0.714 | 0.901 | 0.911 | 0.892 | 0.711 | 0.901 | 0.854 | 0.896 |
| mix swing probe | 1.15 | 1.15 | 1.15 | 1.389 | 1.263 | 1.15 | 1.15 | 1.485 | 1.15 |
| vocal swing | 1.098 | 1.05 | 0.976 | 1.126 | 0.977 | 1.084 | 0.952 | 1.043 | 1.046 |

Reference arms (not re-run, from spike_thin_band): baseline 0.091 / skipped 6 / swing 1.45; A1 vocal-only 0.818 / 0 / 1.08;
B3 band -12 dB 0.637 / skipped 1 / swing 1.26.

## Reading
- The carve cleared the spectral overlap the finding named (kit +17 dB over voice at 3-8 kHz became voice +14.7 dB over band), and
  recall rose from 0.09 to 0.65, about what simply turning the band down 12 dB gave (0.64). The words are mostly back but not to the
  vocal-only 0.82. So the 3-8 kHz overlap is a large part of the loss; whatever remains (0.65 vs 0.82, skipped lines still on 3/8 seeds)
  is from something the carve does not touch: band energy below 250 Hz and above 8 kHz (left uncarved on purpose), the band's
  rhythmic/harmonic content being copied as a competing "line", or the voice-lane level 10 dB margin being not enough. Not isolated here.
- Swing is not recovered: cover mix swing 1.15 despite the guide carrying 1.39. Unlike B3 (1.26) the carved guide gives slightly less.
  Possible cause (untested): the carved band loses the kit's off-beat energy in the 250-8k lanes that the probe reads and ACE copies.
- aas coverage 0.896 is as high as vocal-only (0.888) while recall is lower: ACE attends to the words but renders them less clearly.

## Control
A1 seed 2 (spike_jazz_words guide, scratch-copy lyrics): stored recall 0.682. Run 1 on the first job after the ComfyUI start: 0.727
(delta 0.045, outside the 0.03 tolerance; the jazz spike already recorded first-job GPU jitter). Re-made on a second freshly started server (again the first job, no warm-up): 0.705 (delta 0.023, kappa 0.65, 0 skipped), which passes. Both
runs kept. C1 itself ran after the control as 8 consecutive jobs on the first server, so seed 1 was not a first job.

## Differences from the earlier spikes (to note)
- Lyrics: C1 covers and scoring use `data/song_spec/lyrics/umka_jazz.ru.txt` (stress fix f5dd1666: line 11 `Проп+ала` instead of the scratch copy's
  `Пропал+а`); B3/A1 reference numbers and the control used `exp_output/fundamentals_acceptance/lyrics/umka_jazz.ru.txt`. Only one stress mark
  differs; the guide's sung syllables come from the build, which was not rebuilt, so the guide was sung with the older stress where it differed.
- ComfyUI port: `run_cover.py` hard-codes 8244, not 8211 (first launch on 8211, killed by PID 2782880, unused).
- Seeds argument of run_cover is a range (`1-8`).

## Files
- `scripts/`: `build_guide.sh`, `run_arms.sh`, `separate_vocals.py`, `swing_vocal_score.py` (copy with path changed), `aggregate.py`.
  Reused unchanged: `spike_jazz_words/scripts/run_cover_spike.py`, `exp_output/fundamentals_acceptance/scripts/swing_probe.py`.
- `guides/` (JSON and MIDI tracked, audio ignored), `takes/`, `aas/` (JSON; npz ignored), `results/` (`table.md`, `harness/`, `harness_ctl2/`,
  `guide_c1.json`, `swing.json`, `swing_vocal_c1.json`, `batch_*.csv`), `logs/`.
- Git-ignored audio: `audio/cover/` (8 covers, control run1 and run2), `guides/*.flac`, `vocals/` (separated vocals, instrumentals).
