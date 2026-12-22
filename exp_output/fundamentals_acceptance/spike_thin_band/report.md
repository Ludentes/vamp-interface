# Spike: thin band, vocal swing, blues vocal-only (2026-12-22)

Answers (written to the brief's enumerations):
- **Part 1: (e) no arm keeps the words.** Medians K=3 recall: B1 bass+kit 0.19, B2 kit only 0.31, B3 full band 12 dB quieter 0.64
  (words-kept needs >= 0.70 and 0 skipped lines; B3 has 1.0 skipped). Recall rises as the band thins in level (B3 is the only
  arm near the vocal-only 0.82); bass+kit is no better than the full band, so the bass walk plus the kit already costs the words.
  Swing probe on the covers: B1 1.15, B2 1.23, B3 1.26 (all < 1.30), so (a), (b), (c), (d) are excluded on both counts.
- **Part 2: (c) in between** (the control passed with the second measure; see below). Vocal swing of the separated vocal:
  A1 vocal-only 1.17, baseline-with-band 1.16, A3 straight 0.85. The singing in the vocal-only covers swings to the same
  small degree as in the band covers (guide dry vocal 1.43, so ACE copies roughly a quarter to a third of the guide's swing
  into the voice, in both cases); the mix probe's drop from 1.45 to 1.08 is therefore the band, not the vocal.
- **Part 3: (b) improves but < 0.70.** Blues `--acc none` K=3: median recall 0.49 (0.36-0.55), skipped 2, vs baseline 0.30
  (skipped 4.5). Merged-line re-score: baseline 0.30 -> 0.32, vocal-only 0.49 -> 0.60 (GigaAM; Whisper 0.30 -> 0.35 and
  0.53 -> 0.66). So 0.02 (baseline) to 0.10 (vocal-only) of recall is the repeated-line measurement, not real loss; the rest is
  real. The merged vocal-only 0.60 (Whisper 0.66) is still below 0.70, and the guide itself only reaches 0.55-0.62 (merged).
  No jazz arm passed words-kept, so the "best Part 1 arm on blues" run was not done.

Everything not named is as in the jazz spike: jazz_ru_a1 +5 (blues +1), Awata pexp60fixvib, tessitura 67, K=3, cs 1.0, acute lyrics,
caption jazz_swing / blues_shuffle, seeds 1-8, turbo ACE workflow via the jazz spike's `run_cover_spike.py`, harness v1.4
(GigaAM primary, Whisper alongside), GPU scoring.

## Control

A1 seed 2 re-made (`ctl_a1_k3_s2`): recall 0.682 = the stored 0.682 (skipped 0, kappa 0.62 vs 0.668). Within 0.03: passes.
Bass-stem control: the build's full piano stem re-derived from `piano_raw.wav` with the same stage_mix path has correlation
0.99999999 and rms ratio 1.0000 against the stored stem, so the bass-only stem (-4.9 dB re the full piano stem) sits at the
level it has inside the full piano.

## Part 1 and Part 2 table (jazz, K=3, seeds 1-8)

| arm | guide recall / skipped | cover recall median (range) | GigaAM / Whisper median | skipped (median) | kappa (median) | aas coverage (median) | cover swing probe (mix) | vocal swing (separated vocal) |
|---|---|---|---|---|---|---|---|---|
| baseline jazz (stored, band) | 0.682 / 0 | 0.091 (0.02-0.43) | 0.091 / 0.091 | 6.0 | 0.75 | 0.588 | 1.45 | 1.164 |
| A1 vocal-only (jazz spike) | 0.75 / 0 | 0.818 (0.68-0.84) | 0.818 / 0.818 | 0.0 | 0.712 | 0.888 | 1.084 | 1.172 |
| A3 vocal-only straight (jazz spike) | 0.795 / 0 | 0.806 (0.70-0.91) | 0.806 / 0.795 | 0.0 | 0.753 | 0.888 | 1.048 | 0.851 |
| B1 bass + kit | 0.682 / 0 | 0.194 (0.09-0.41) | 0.194 / 0.205 | 5.0 | 0.776 | 0.746 | 1.15 | 1.101 |
| B2 kit only | 0.705 / 0 | 0.306 (0.18-0.57) | 0.306 / 0.33 | 3.5 | 0.749 | 0.821 | 1.232 | 1.089 |
| B3 full band -12 dB | 0.682 / 0 | 0.637 (0.55-0.73) | 0.637 / 0.614 | 1.0 | 0.784 | 0.841 | 1.263 | 1.081 |

Per-seed recall: B1 [0.182, 0.091, 0.295, 0.409, 0.182, 0.386, 0.205, 0.136]; B2 [0.295, 0.182, 0.568, 0.455, 0.318, 0.25,
0.25, 0.5]; B3 [0.614, 0.545, 0.705, 0.705, 0.727, 0.545, 0.659, 0.545].
Per-seed vocal swing: baseline [1.18, 1.15, 1.34, 0.90, 1.12, 1.10, 1.33, 1.18]; A1 [1.37, 1.01, 1.17, 1.16, 1.17, 1.25, 1.44,
1.13]; A3 [0.84, 1.11, 0.72, 0.79, 0.85, 0.90, 0.85, 0.94]; B1-B3 in `results/table.md`.
Guides' mix swing probe: B1-B3 1.389 each (as the baseline guide, 1.39); vocal-only guides read 0.87-0.97 (probe invalid there).

The guides are intelligible (recall 0.68-0.70, 0 skipped) like the baseline guide; the loss is again inside ACE. B3 B1 B2
differ only in the accompaniment: bass+kit (B1) loses the words as much as the full band, kit alone (B2) slightly less, and
level matters most (B3).

## Part 2: the measure and its control

Separator: Kim `vocals_mel_band_roformer` through audio-separator (the first step of `exp_output/ace_pauses/scripts/dereverb_remix.py`,
models in `exp_output/ace_pauses/models`), no de-reverb; separated vocals in `vocals/` (git-ignored).
- Measure 1 (`scripts/swing_vocal.py`, blind: fixed 120 bpm beat grid with a fitted lag, onset-strength peak in each beat's
  phase 0.3-0.8, ratio p/(1-p)). **Failed the control**: swung dry guide vocal 0.72 (paired variant 0.90), straight 1.15
  (paired 1.18); the synthetic voice's legato notes give too few onset peaks (15-29 paired of 82 intervals) and the swung
  vocal's laid-back on-beats shift the grid. Not used for any answer.
- Measure 2 (`scripts/swing_vocal_score.py`), written after measure 1 failed and specified in its header before it was run on
  anything: the guide's score MIDI gives each note's expected time; the actual onset is the onset-strength peak within
  +-0.09 s; the beat offset is the median of the on-beat notes' displacement (laid-back vocal and ACE lag); each off-beat note's
  ratio is read from it. **Control passed**: swung dry guide 1.432 (score's own 1.462), straight 0.927 (score 1.000); the
  criteria (>= 1.3, <= 1.1) were fixed by the brief. It was run once on the control; the cover numbers above are its first run.
- Reading: the straight arm A3 reads 0.85 and A1 1.17, so the measure does distinguish a straight cover from one
  that kept some swing, but note the straight read is below 1.0 and the swung covers are far below the guide's 1.43: ACE keeps
  about a quarter to a third of the guide's swing in the singing, with or without the band. Single seeds spread 0.9-1.44.
  Caveat: measure 2 scores onsets at the score's note positions, so a take where ACE moved a syllable by more than 0.09 s is
  measured on the wrong peak (adds noise, not a bias toward swing).

## Part 3: blues

| arm | guide recall / skipped | cover recall median (range) | GigaAM / Whisper median | skipped (median) | kappa (median) | aas coverage (median) |
|---|---|---|---|---|---|---|
| baseline blues (stored, band) | 0.5 / 2 | 0.304 (0.21-0.41) | 0.304 / 0.295 | 4.5 | 0.674 | 0.767 |
| blues vocal-only (`--acc none`) | 0.554 / 2 | 0.491 (0.36-0.55) | 0.491 / 0.527 | 2.0 | 0.482 | 0.901 |

Per-seed vocal-only recall [0.393, 0.482, 0.464, 0.357, 0.518, 0.554, 0.554, 0.5]. Kappa fell to 0.48 (below the 0.5 gate):
the melody follows the score less without the band (a cost the jazz spike did not see: 0.71).
Merged AAB lines (9 sung lines -> 6; `scripts/blues_merged.py`, `results/blues_merged.json`; reference = the 6 distinct lines,
the full ASR hypothesis, multiset recall as in the harness, skipped lines re-aligned to the merged list):

| | recall as scored | recall merged | skipped as scored | skipped merged |
|---|---|---|---|---|
| baseline covers, GigaAM (median) | 0.304 | 0.324 | 4.5 | 3.0 |
| vocal-only covers, GigaAM | 0.491 | 0.595 | 2.0 | 1.0 |
| baseline covers, Whisper | 0.295 | 0.351 | 6.0 | 4.0 |
| vocal-only covers, Whisper | 0.527 | 0.663 | 3.0 | 1.0 |
| texture guide, GigaAM / Whisper | 0.500 / 0.607 | 0.595 / 0.649 | 2 / 1 | 0 / 0 |
| vocal-only guide, GigaAM / Whisper | 0.554 / 0.643 | 0.622 / 0.730 | 2 / 1 | 0 / 0 |

Reading: merging helps because the merged reference needs one clear copy of a repeated line instead of two, which is generous;
the baseline is lost mostly for real (0.32 merged), the vocal-only covers recover about 0.1 of apparent loss. Whisper
reads the vocal-only covers at 0.66 merged, close to 0.70, but the primary (GigaAM) 0.60 is not.

## Files

- `brief.md` (the brief), `progress.md`, `report.md`.
- `scripts/`: `make_bass_stem.py` (bass-only piano stem), `thin_guide.py` (wrapper on `scripts.music_symbolic.guide`, no change to
  `scripts/`), `build_guides.sh`, `run_arms.sh`, `guides.sh`, `separate_vocals.py`, `swing_vocal.py`, `swing_vocal_score.py`,
  `blues_merged.py`, `aggregate.py`.
- `results/`: `table.md`, `harness/` (per-take harness JSON + md), `guide_b1..b3.json`, `guide_blues_none.json`, `swing.json`,
  `swing_vocal_*.json`, `blues_merged.json`, `bass_stem.json`, `sep_list.txt`, `batch_*.csv`. `takes/`, `aas/` (JSON; npz git-ignored), `logs/`.
- Git-ignored audio: `audio/cover/` (covers), `guides/` (guide audio; MIDI and JSON are tracked), `stems/` (bass stem), `vocals/` (separated vocals and instrumentals).
