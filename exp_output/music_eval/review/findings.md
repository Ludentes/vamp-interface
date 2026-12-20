# Review of scripts/music_eval (independent code review, 2026-12-20)

Reviewed code: `scripts/music_eval/*.py`, `uvrun.sh`, `tests/music_eval/test_music_eval.py`. The code changed while
the review ran (room became time-resolved, `reverb_late` gate added, VERSION 1.2, about 12:59). The reviewed state is
copied to `exp_output/music_eval/review/snapshot/`, and line numbers below refer to it. Everything ran on CPU only.
The original suite still passes (20/20).

Reproductions are in `exp_output/music_eval/review/probes/`. A probe that FAILS shows the bug. Run them with:

    CUDA_VISIBLE_DEVICES="" bash scripts/music_eval/uvrun.sh python -m pytest -q -p no:cacheprovider exp_output/music_eval/review/probes

Result: 14 fail (all bugs) and 2 guard tests pass.

## High

### Melody: integer histogram bin edges make the estimated transposition wrong for slightly flat singing
`pitch.py:121-122`. The bins are `np.arange(30, 100)`. Integer MIDI score notes sit exactly on the bin edges, so a
vocal 0.02 semitones flat lands in the bin below. The overlap then peaks at k = -1, `transpose_st` reports -1, and
`pitch_acc_50c_transp` drops to 0.0 for a perfect performance. Because the DTW cost uses `ss + k`, the alignment is
also run against the wrong key.
Repro: `probes/test_p01_transposition_bin_edge.py`. A shift of -0.02 or -0.1 gives transpose -1 and transp acc 0.0.
A shift of +0.02 or +0.3 gives 0 and 1.0.
Fix: centre the bins on integers, `bins=np.arange(29.5, 100.5)`. Better still, pick k by the circular cents error
(median of `vm - sc` over frames where both are voiced, rounded).

### Melody: DTW manufactures pitch accuracy, so the right notes in the wrong order pass the 0.60 gate
`pitch.py:207`. The band is `band_rad=0.25`, a quarter of the song, about 45 s on a 3-minute song. Horizontal and
vertical steps cost nothing extra. Rest-vs-rest cells cost 0, so the path can travel cheaply through rests and
attach each score note to any vocal frame with the same pitch class.
Repro: `probes/test_p02_dtw_shuffled_melody.py`. The test score's pitches are shuffled into a random order (5
shuffles). The resulting `pitch_acc_50c` values are 0.64, 0.50, 0.53, 0.70 and 0.64. Three of the five pass the
`melody_pitch >= 0.60` gate. The unwarped chance level is about 0.2. Neither `band_rad=0.05` (0.46-0.61) nor
`weights_add=[0, .3, .3]` (0.50-0.64) removes the problem.
Fix: gate on a number the warp cannot inflate. One option is accuracy after the global offset only, which is
already computed as `best_off`, plus at most a small band of 1 to 2 s absolute. The other is a chance-corrected
score: the same DTW accuracy against a note-shuffled copy of the score, reported as `acc - acc_null`. Keep the DTW
number as a diagnostic only.

### Batch reuse ignores changes to lang, lyrics, score and --asr
`evaluate.py:184,191`. A stored JSON is reused whenever the audio sha256 and VERSION match. The row's
lang/lyrics/score and the `--asr` list are never compared. Adding lyrics or a score MIDI to the CSV, or fixing a
wrong `lang`, silently keeps the stale result: intelligibility and melody stay missing, and the gates come from the
old inputs. This happens with or without `--refresh`.
Repro: `probes/test_p04_batch_reuse_ignores_inputs.py`, where evaluate is never called after the lyrics column is
added.
Fix: reuse only if `(sha256, VERSION, lang, lyrics path + its sha, score path + its sha, asr)` all match the stored
fields. The JSON already stores lang, lyrics and score; add the asr list and the file hashes.

### A render with no detected vocal passes every structure and start gate
`gates.py:42-43` together with `spectral.py:47-49` and `spectral.py:190`. With no vocal segments,
`first_vocal_s=None` and `longest_vocal_gap_s=None`, so both gates are skipped as "absent metric". `outro_s=0.0`
passes. A song with no vocal at all, or a separation failure, fails nothing structural, and with no lyrics or score
it fails no gate at all.
Repro: `probes/test_p05_no_vocal_passes_gates.py` (60 s loud tone, silent vocal: `failed == []`).
Fix: when `segs` is empty, set `first_vocal_s = duration` (and `longest_vocal_gap_s = duration`), or add an explicit
gate on `structure.vocal_time_s > X`. More generally, have `check()` distinguish "not applicable" (no lyrics, no
score) from "metric missing although the dimension ran", and fail the second.

## Medium

### Room: frame-to-time drift (220 vs 220.5 samples per hop) breaks tail_db / tail_db_late late in the song
`spectral.py:68-93`. `frame_db(..., hop_s=0.005)` uses `int(0.005*44100) = 220` samples. `room` converts frame
indices to seconds with 0.005, so time drifts by 0.23 %: 0.28 s at 120 s and 0.39 s at 170 s. The phrase "end" `e`
(line 86) used for `tail_db` lands that far after the real end, so before and after are both measured in the
tail or in silence. Dry phrases give `tail_db` = -130 dB at t=0 but 0.0 dB at t=170 s. A 0.3 s tail gives -29 at
t=0, -54 at 60 s and -116 at 120 s. `decay_ms` happens to be robust, because its search window still covers the
tail. `tail_db_late` was built for the "more reverb towards the end" complaint, and it is measured exactly where the
drift is worst. The other `frame_db` callers use exact hops (441 and 2205 samples).
Repro: `probes/test_p03_room_hop_drift.py`.
Fix: in `room`, use `hop = int(0.005*sr)/sr`. Better, make `frame_db` return the true hop or the frame times, so
callers cannot disagree.

### Completeness: a line sung once is counted as repeated
`completeness.py:64-92`. Paired hypothesis words with no paired neighbour are not "anchored", so they join the
"unpaired" runs the repeat search scans. That search can then re-use words the main alignment already paired to the
same line. Two cases trigger it. In the first, the ASR inserts a token between every word (melisma "oh"): the line
has coverage 1.0 and status ok, and is also counted repeated (coverage 1.0). In the second, a 5-word line with
alternating misheard words: coverage 0.6 and counted repeated. Either case fails the `no_repeated_line` gate on a
correct render.
Repro: `probes/test_p06_completeness_false_repeat.py`, where 2 tests fail. The 9-word alternating case passes
because 5/9 < 0.6; it is kept as a guard.
Fix: build runs from hypothesis indices that are not in `matched_hyp`; never feed already-paired words to the
repeat search. If isolated fuzzy pairings must not split a run, do not let them count towards a repeat:
substitute "\x00" for them in `avail`.

### Timbre: hf_hnr_db cannot detect "buzzy/metallic" on a vibrato voice, so the metallic gate cannot fire
`spectral.py:125-133`. Each 93 ms STFT frame takes one f0 sample, and bins count as on-harmonic within ±0.15 of the
harmonic number. At 4-8 kHz with f0 = 220 Hz the harmonic number is 18-36, so ordinary ±50-cent vibrato smears
each harmonic across more than one harmonic spacing inside the window. A perfectly harmonic 40-partial tone scores
45.8 dB without vibrato and 5.9 dB with vibrato, under the `<= 6` gate. The f0 track used was exact, so on real
sung vocal (which almost always has vibrato) the gate passes almost regardless of buzz.
Repro: `probes/test_p10_vibrato_hnr.py`.
Fix: a short window (n_fft 1024-2048, still enough bins at 4-8 kHz), or per-frame comb tolerance scaled by the
f0 change across the window (`|Δf0/f0|·h`), or a harmonicity measure that does not need the f0, such as the
cepstral peak or autocorrelation HNR on 4-8 kHz band-passed frames. At minimum, validate the gate on vibrato
material.

### Melody: onset detection misses legato note changes (glides)
`pitch.py:147`. `prev` follows the current frame whenever the step is ≤ 0.7 st. A note change that crepe's Viterbi
smooths into a glide of steps under 0.7 st per 10 ms never registers as an onset. A legato line with 40 ms
whole-tone glides finds 1 onset for 24 notes. `onset_f1_100ms` is then low for a perfect legato performance. The
synthetic test passes only because its notes are separated by 50 ms rests.
Repro: `probes/test_p09_legato_onsets.py`.
Fix: compare against a slow reference (median of the last 50-80 ms of the current note) rather than the previous
frame, or segment with a pitch-step detector on a smoothed contour (e.g. change point when |median(next 50 ms) −
median(prev 50 ms)| > 0.7).

### Aesthetics subprocesses are not isolated from the harness environment
`aesthetics.py:66,103`. Child `uv run --no-project --with ...` processes inherit `VIRTUAL_ENV` from the harness's
own `uv run`, and uv layers the `--with` env on top of it. The "own environment" therefore also sees the harness's
packages: scipy, mido, librosa, numpy<2.4, torch. Confirmed: `import mido` works in the child. A version conflict
can resolve to the harness copy silently, which makes the SongEval and Audiobox numbers depend on uvrun.sh pins.
Repro: `probes/test_p13_nested_uv_env_leak.py` (run under uvrun.sh).
Fix: `subprocess.run(..., env={k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "PYTHONPATH")})`,
or `uv run --isolated`.

## Low

- **A wordless lyric line always counts as skipped.** `completeness.py:55`. `lyric_lines` keeps a line such as `—`
  or `...`, `normalise` turns it into `[]`, and coverage is 0/1 = 0, so the status is "skipped" and
  `no_skipped_line` fails on every render. Repro: `probes/test_p07_empty_line_counts_as_skipped.py`. Fix: drop
  lines with no words after `normalise`, either in `intelligibility()` or in `analyse()`.
- **Real hyphenated words can never be recalled.** `textnorm.py:50`. Every hyphen inside a word is removed as a
  syllable mark, so a plain lyric file with "кто-то", "по-моему" or "new-year" yields the token "ктото". The ASR's
  "кто-то" becomes ["кто", "то"], so the word is never recalled. This is latent: the current Umka files use " - "
  or "—" for real dashes. Repro: `probes/test_p08_hyphenated_words.py`. Fix: strip syllable hyphens only in files
  of our own syllabified format (detect '+' marks), or split on the hyphen instead of deleting it. Both ref and hyp
  then give two tokens.
- **The repetition-loop filter drops real refrains.** `textnorm.py:64-67`. Any clip of 8 or more words where one
  word makes up more than 40 % is dropped, even when the lyric itself repeats the word ("Umka, Umka, Umka, Umka,
  come and play with me"). The clip's words then count as missed. Repro:
  `probes/test_p12_hallucination_drops_real_refrain.py`. Fix: exempt a word if its share in the clip is not above
  its share in the reference lyrics (pass the reference to `hallucinated`), or raise the bar to about 0.6 with
  `len(set) <= 2`.
- **One failing file blanks cached aesthetics scores for the whole batch.** `aesthetics.py:75,110`. When the
  subprocess fails, every path gets `{"error": ...}`, including paths already cached. Repro:
  `probes/test_p11_songeval_error_drops_cache.py`. Fix: give the error only to `todo` paths and return cached
  values for the rest.
- **`hnr()` can return None, which then crashes in `round`.** `spectral.py:133,141`. `round(None, 2)` raises a
  TypeError, which would abort the whole song and, in batch mode, the whole batch. This is unlikely with
  f0 ≤ 1100 Hz, but it is unguarded. Fix: `None if x is None else round(x, 2)`.
- **ASR clips are split blindly.** `audio.py:143`. Vocal spans longer than 20 s are split at equal times, so a word
  at the cut is lost or split in two. Spans merge across gaps under 0.35 s, so continuous sung passages of over
  20 s are common. Fix: cut at the lowest-energy 10 ms frame within ±2 s of the even split point.
- **Clipping is counted on the mono, resampled mix.** `spectral.py:167`. `clipped_samples` uses the mono downmix,
  so one-channel clipping is missed, and resampling a 48 kHz ACE output to 44.1 kHz moves the peaks. Not gated.
  Fix: count on the original-rate stereo samples.
- **Separation input is written as 16-bit PCM.** `audio.py:87`. `sf.write` of float32 to .wav defaults to PCM_16,
  so values over 1.0 are clipped before separation. Fix: `subtype="FLOAT"`.
- **Batch runs have no per-song error handling.** `evaluate.py:181-207`. One exception aborts the batch before
  results.csv is written. The JSONs written so far survive, so a rerun resumes. Fix: try/except per row and
  record the error.
- **Censored room decays are reported as measured values.** `spectral.py:85`. When the decay never reaches −25 dB
  before the next phrase, `len(seg)-k0` is reported as if measured, so a heavy reverb with short gaps reads
  shorter than it is. Fix: report the share of censored ends, or exclude them.
- **A swapped line order is reported as one skipped line plus one repeated line.** Monotone alignment cannot pair
  a line sung out of order, so it appears as both. This is defensible, but worth one line in the report.

## Checked and found correct

- **MIDI tempo map.** `pitch.py:74-110`. The note starts of `en_s5/midi/vocal.mid` (100 tempo events) agree with
  mido's playback timing to within 1.4e-14 s.
- **DTW path orientation.** `wp[:, 0]` is the score row and the reverse is correct. The global-offset sign and the
  onset correction are consistent.
- **Frame and time units elsewhere.** crepe hop is 160 at 16 kHz, which is 10 ms (`HOP_S`). `vocal_segments` uses
  441 samples and `structure` uses 2205, both exact. The timbre STFT time-to-f0 index is exact. ASR clip indexing
  at 16 kHz is exact.
- **`asr_chunks`.** The pieces of an evenly split span get no padding, so clips never overlap.
- **`pick_vocal`, the gate language filter, `recall`, `cer` and `wlcs` backtracking.** All fine. `analyse`
  handles an empty hypothesis: every line is skipped and there are no repeats.

## Files written

- `exp_output/music_eval/review/findings.md` (this file)
- `exp_output/music_eval/review/progress.md`
- `exp_output/music_eval/review/snapshot/` (copy of the reviewed code)
- `exp_output/music_eval/review/probes/_helpers.py` and `test_p01` … `test_p13` (13 probe files)
- Scratch, not needed: `/tmp/claude-1000/s/252943243175/scratchpad/explore.py` and `room.py`. They are copied into
  `probes/scratch/` for the record.
