# Review: phrase checker, corpus builder, sung preview, listening-pack changes (2026-12-20)

Scope: uncommitted `scripts/music_spec/phrase_check.py`, `phrase_corpus.py`, `render_preview.py`,
`listening_pack.py`, new tests in `tests/music_spec/test_scorer.py`, and
`exp_output/song_spec/analysis/grading_vs_ratings.py`. Read-only on scripts and tests.
Test suite: 44 passed (`pytest tests/music_spec -q`).

Probes are in `exp_output/song_spec/review/repro-phrase-check/`. Each runs from the repo root with
`uv run --no-project --with numpy [--with music21] [--with pronouncing] python -I <probe>`.

## Findings, by severity

### M1 (medium-high): the "short last note, runs straight on" flag barely fires, and the choppy test passes on other flags
- `phrase_check.py:190` flags `f[feat] < cal[feat]["p10"]`. The corpus p10 values sit on mass points:
  - `final_held_beats` p10 = 0.5: 3.1 % of real phrases are below it and 10.3 % sit exactly on it.
    A line ending on a half-beat eighth note with no rest after it (the textbook "runs straight on"
    case) gives 0.5 and is **not** flagged. Only endings shorter than half a beat are flagged.
  - `final_vs_median` p10 = 1.0: 1.5 % below, 30.2 % exactly at it. The text says "no longer than
    the notes before it", but the flag only fires when the last note is *shorter* than the median.
    An equal-length last note is never flagged, which contradicts the text.
  - The thresholds flag about 3 % and 1.5 % of real phrases, not the 10 % the docstring implies.
- `test_phrase_check_flags_choppy_lines_against_real_songs` (test_scorer.py, choppy block): line 1
  has `final_held_beats` 0.5, which is not below p10, so the intended flag does not fire. The test's
  `any("short" in x ...)` matches the **bars** flag ("the line is very short: a fragment"). The other
  flag that fires is `final_vs_median`. The test passes for the wrong reason.
- Reproduction: `p1_choppy_test_flag_source.py` (prints `final_held_beats flag fired: False`) and
  `p12_threshold_ties_at_p10.py` (mass-point table).
- Fix direction: use `<=` where the text means "no longer than", or a mid-rank percentile like
  `percentile()` already does. Make the test assert on the feature name, not on the substring "short".

### M2 (medium): the song-level "lines that end on a strong beat" check can never fire
- `phrase_check.py:198-202`. The corpus 10th percentile of `share_final_strong` is 0.0, and the
  check is `v < p10`. A draft in which every line ends off the beat (share 0.0) passes.
- Why p10 is 0: 1320 of 8604 corpus songs (15 %) have no strong phrase ending. There are two reasons:
  - Folk syncopated or anticipated endings, where a long final note is tied from an off-beat (Essen
    `han1/han2`, which are Chinese folk songs, and `erk`, `zuccal`, `kinder`).
  - `weight()` has no 0.75 position in 2-beat metres (2/4, 6/8, 6/4), so beat 2 counts as weak.
- Bach chorales end 95 % of phrases on a strong beat; Essen ends 55 %.
- Reproduction: `p5_song_share_checks_that_cannot_fire.py`, and `p6_essen_zero_strong_endings.py han2`
  (prints example tunes with their line-end beats).

### M3 (medium): `repetition` and `leap_recovery` measure misaligned data
- `phrase_check.py:82-85`. `ints` is built per phrase, so each phrase loses one interval, while
  `notes` is the flat list. After phrase 1, each n-gram pairs intervals with the durations of notes
  shifted by the phrase index. Two **identical** phrases give `repetition = 0.0`.
- `phrase_check.py:83`. `leaps` pairs the last interval of a phrase with the first interval of the
  next phrase. The real jump across the boundary is ignored. Leap recovery is therefore judged
  against an unrelated interval.
- Both features go into the calibration quantiles, `percentile_vs_real_songs` and the Spearman table
  in `grading_vs_ratings.py`. That makes the `repetition` correlation with ratings meaningless as it
  stands.
- Reproduction: `p8_song_features_grams_and_leaps_misaligned.py`.

### M4 (medium): half-cadence credit only for drafts, never for the Essen corpus
- `phrase_check.py:73`. `final_stable` counts degree 2 or 7 as stable only when `func == "D"`. Essen
  has no chords (`func` None), so its 2 and 7 endings, 17.2 % of Essen phrases, always count as
  unstable. Drafts with chords get the credit.
- The calibrated `share_final_stable` distribution is dominated by Essen (8240 of 8604 songs). It is
  therefore set too low, and drafts are measured on a more generous rule than the reference.
  `final_stable` thus compares different quantities in the corpus and in drafts.
- A smaller asymmetry: Bach `func` comes from the bass note (an inverted V counts as "other"), while
  drafts use the chord root (`from_spec`, `phrase_check.py:118`).
- Reproduction: `p13_half_cadence_credit_asymmetry.py`.

### M5 (medium): `approve()` saves any answer except "y" as False
- `listening_pack.py` (the new `extra` loop in `approve`). `(v == "y")` stores "yes", "Y.", "да" and
  "maybe" as `False` without a warning. The approve column, by contrast, is validated (`y`/`n` or
  the row is skipped). `most_unfinished_line` is stored as free text ("line 2" is kept verbatim).
- Reproduction: `p11_approve_extra_fields.py` (prints `ends_finished: False` for "yes").
- Fix direction: accept y/n only and report other values in `problems`, as the approve column does.

### L1 (low-medium): `grading_vs_ratings.py` reads ratings from approvals.json without checking which pack they came from
- `grading_vs_ratings.py:21,33`. The script uses `ratings[d]["score"]` with the key of
  `winners-2026-12-20`. `approve` overwrites each draft's record, and the `winners-sung-2026-12-20`
  pack rates the same drafts. Once that pack is approved, the script quietly correlates the sung
  ratings while its docstring still says "plain-tone previews". It should check
  `ratings[d]["pack"] == "winners-2026-12-20"`, or read that pack's ratings.csv. `TAG` is unused.

### L2 (low): the sung preview can turn the whole file into NaN through an unwritten sample of `np.empty`
- `render_preview.py`, in `sing`: `pitch = np.empty(...)` is filled note by note with `int()`
  sample bounds. Notes stay in one breath when the next onset is ≤ prev end + 1e-6 quarter, so a
  sub-sample gap (float rounding, tuplets) can leave a sample unwritten. Its garbage value goes into
  the one-pole glide (`acc` carries it forever) and into `peak` normalisation. In the probe, NaN
  makes all 220,500 samples NaN.
- No current draft hits it: the probe scans all drafts and finds 0 such breaths. The fix is cheap:
  use `np.full(..., np.nan)` and forward-fill, or fill to the next note's start.
- A related edge case: a breath shorter than one sample (`s1 == s0`) gives an IndexError at
  `pitch[0]` and `mask[-1]`. This is unlikely.
- Reproduction: `p9_sung_uninitialised_pitch.py`.

### L3 (low): Essen `rest_after` drops a rest at the start of the next line
- `phrase_corpus.py:101`. `nxt = items[i][0]` is the next *item*, which may be a rest. A line
  followed by `z D E D` gets `rest_after 0.0` instead of 1.0. Bach (`next` non-rest note) and drafts
  (next note onset) measure up to the next note, so the corpus and drafts disagree here. It affects
  345 of 49,030 Essen body lines (0.7 %).
- Reproduction: `p7_essen_leading_rest_lost.py`.

### L4 (low): misleading finding text for the song's last note
- `phrase_check.py:207-209`. `end_held_beats` is the last note plus a fixed 4-beat breath. The
  finding reads "the song stops on a short last note (4.5 beats; real songs: median 5)" for a
  0.5-beat note. It should subtract the 4 or say "note + ending breath". This is seen in p1's output.

### L5 (low): Bach phrase ends lost when the fermata sits on a tie continuation
- `phrase_corpus.py:50,128`. `merge_ties` folds a tie-stop note into the previous item, and the
  fermata test looks only at the first note. Two phrases then merge. This affects 10 of 2233
  soprano fermatas.
- Also, a chorale whose soprano holds a `Chord` raises in `merge_ties` and is skipped silently. This
  affects 1 chorale.
- Reproduction: `p4_bach_fermata_lost_on_tie.py`.

### L6 (low): test names and comments promise more than the tests check
- `test_phrase_corpus_reads_essen_lines_as_phrases` calls `to_song` with a hand-made split. It never
  runs `essen()`'s line split: the per-line counts, the count-mismatch skip, `nxt`, trailing-rest
  trimming and the end-of-song breath. p7 shows a gap in exactly that code.
- `test_listening_pack_is_blind_and_gates_render` asserts "no silent padding" over the last 3 s.
  `render()` still appends 1 s of silence (`+ SR`), and the 3 s window hides it. This is minor, but
  the comment overstates it.

### Info (no bug): units, metre and corpus composition
- Units agree. Drafts use quarters divided by `spec.beat_length`; the corpus uses music21
  quarterLength divided by `TimeSignature.beatDuration`. 6/8, 3/8, 12/8, 4/4 and 2/2 map the same
  way, and the weights agree at the ≥ 0.75 threshold. Pickups are handled: music21 gives an ABC
  anacrusis beat 3 in measure 0 (`p2_abc_pickup_beats.py`).
- Essen line split: only 8 of 8248 metred tunes are skipped, so it is not a silent-loss problem.
  Running p3 on 400 tunes kept 397, with 2 meterless and 1 mismatch.
- `bars` and beats depend on the notated metre. Many Essen tunes are written in 4/2, 3/2 or 6/2
  (`altdeu`: about 50 % of the first 400 tunes), where a bar is two 4/4 bars. "Phrase length in
  bars" is therefore not the same unit as in a 4/4 draft. The p10 of 1.67 bars mixes notations.
- The corpus includes about 1,200 Chinese folk songs (`han1`, `han2`), which are pentatonic and have
  syncopated endings. Their weight in the reference for Russian and English pop drafts is a choice
  to note.
- `share_final_T_or_D` and `end_over_I` are calibrated on the 364 Bach chorales only.
- The sung-preview "dip" at syllable onsets is a one-sample gain step, but it does not produce a
  measurable click: the jump at onset is smaller than normal waveform slope (`p10_sung_dip_step_click.py`).
- The end-of-song `rest_after` is consistent: 4 beats for drafts and Essen; Bach uses 4 quarters
  divided by the beat, which is 2 beats in its one 3/2 chorale.

## Files written
- `exp_output/song_spec/review/subagent-review-phrase-check.md` (this report)
- `exp_output/song_spec/review/progress-phrase-check.md`
- `exp_output/song_spec/review/repro-phrase-check/p1_choppy_test_flag_source.py`
- `.../p2_abc_pickup_beats.py`
- `.../p3_essen_yield_and_final_beats.py`
- `.../p4_bach_fermata_lost_on_tie.py`
- `.../p5_song_share_checks_that_cannot_fire.py`
- `.../p6_essen_zero_strong_endings.py`
- `.../p7_essen_leading_rest_lost.py`
- `.../p8_song_features_grams_and_leaps_misaligned.py`
- `.../p9_sung_uninitialised_pitch.py`
- `.../p10_sung_dip_step_click.py`
- `.../p11_approve_extra_fields.py`
- `.../p12_threshold_ties_at_p10.py`
- `.../p13_half_cadence_credit_asymmetry.py`
