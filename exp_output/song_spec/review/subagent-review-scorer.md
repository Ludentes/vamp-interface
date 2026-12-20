# Code review: scripts/music_spec (song-spec scorer)

Reviewer: Claude subagent, 2026-12-20. Read-only on the code; nothing under scripts/, tests/, data/ or docs/ was edited.

Scope: score_spec.py, spec.py, lyrics.py, align.py, corrupt.py, compose.py, compare.py, render_preview.py, yue2_draft.py,
tests/music_spec/test_scorer.py. Reference: docs/research/2026-12-20-song-spec-scorer-design.md and
docs/research/2026-12-20-song-spec-drafting-comparison.md. abc_native.py was read only as the parser contract.

Baseline: `uv run --no-project --with pytest --with pronouncing --with numpy python -I -m pytest tests/music_spec -q` passes 23/23.

Every finding marked CONFIRMED has a reproduction script in `exp_output/song_spec/review/repro/`. Run each from the repo
root with `uv run --no-project --with pronouncing --with numpy python exp_output/song_spec/review/repro/<script>`.

## Summary

| ID | Severity | Status | Where | One line |
|---|---|---|---|---|
| F1 | high | confirmed | spec.py:107-111 (`bar_at`) | Every downbeat after bar 1 is attributed to the previous bar: metric weight 0.5, not 1.0 |
| F2 | medium | confirmed | compose.py:54 | `#` starts a comment, so sharp keys (`F#m`) silently become `F` and sharp pitches crash |
| F3 | medium | confirmed (latent) | score_spec.py:47-79 (G1) | G1 never checks that sidecar line breaks match the lyric file's lines |
| F4 | medium | confirmed | score_spec.py:244-251 | `harmonic_rhythm` counts chords in bars with no singing (YuE2 intros/outros) and the first chord; penalises 2 YuE2 drafts |
| F5 | medium | confirmed | score_spec.py:260-277 | `cadence` scores a pickup into the verse as an "intro" section end, and re-scores an empty section's previous end |
| F6 | medium | confirmed | align.py:177-193 vs scorer | The "best-case" DP aligner optimises a proxy; one-note moves raise the scorer's text mean for 4 stored YuE2 sidecars |
| F7 | medium-low | confirmed | score_spec.py:137-143 | `stress_fit` breaks metric-weight ties by duration; the design says ties count half |
| F8 | medium-low | confirmed | score_spec.py:186-199 | `leap_recovery` threshold is >5 st (design: >4); `development` is per-phrase best match (design: mean over pairs) |
| F9 | medium-low | confirmed | compare.py:44-59, 75-78 | `onset_f1` is not the D.1 interval F1 (asymmetric, phase-sensitive); `summary` crashes on parse-failed results |
| F10 | low | confirmed | several | Key changes ignored; `m(maj7)` final chord read as major; G4 misses pre-chord notes; G5 exempts cross-line leaps; punctuation-only lyric line |
| F11 | low | confirmed | tests/, corrupt.py | Tests that cannot catch F1; self-similarity test trivially true; calibration only on Silent Night (18 non-drops on YuE2 drafts) |

Impact on the published results (r16): selection winners do not change with F1 and F4 fixed (en_A, ru_A, en_s5, ru_s5).
Pool text means move: author EN 0.984 -> 0.997, author RU 0.957 -> 0.972, YuE2 EN 0.916 -> 0.900, YuE2 RU 0.875 -> 0.821.
So the published table understates the author-vs-YuE2 text gap. YuE2 harmony rises slightly: EN 0.755 -> 0.761, RU 0.770 -> 0.791.
`downbeat_function` is 1.0 for every draft today (a dead metric), because no downbeat after bar 1 is ever seen.

## Confirmed findings

### F1 (high): `Spec.bar_at` returns the previous bar at an exact barline

- **File:** scripts/music_spec/spec.py:107-111.
- **Code:** `if b[0] <= t < b[0] + b[1] + 1e-9: return b`.
- **Cause:** at t = start of bar k+1 (= end of bar k), bar k matches first because of the `+ 1e-9` on the upper bound.
  `metric_weight` then sees pos = bar length instead of 0. That position lands on a beat, so the weight is 0.5.
- **Repro:** r01_bar_at_downbeat.py.
  - Silent Night: bar_at(3.0) returns bar 1, and the weights at the bar starts are [1.0, 0.5, 0.5, 0.5].
  - Only 1 of 12 barline notes gets weight 1.0. en_A: 0 of 15.
- **Effects** (r02, r11, r16):
  - **`downbeat_function` is always 1.0.** With the fix it drops for 11 YuE2 drafts, e.g. en_s13 1.0 -> 0.61 and
    ru_s4 1.0 -> 0.64.
  - **`stress_fit` changes for 4 of 6 author drafts and for 8 YuE2 drafts.** For example, en_C goes 0.85 -> 0.97 and
    ru_B goes 0.92 -> 1.00.
  - **The aligner's `gain` uses the same weights**, so the stored YuE2 "best-case" sidecars were optimised against
    wrong downbeats. Re-aligning with the fix changes text means by up to +0.03 (ru_s14, ru_s15, ru_s2, en_s5).
  - **Also affected:** `syncopation` and `chord_tone_fit` read `metric_weight` too. Their thresholds (≤0.25, ≥0.5) are
    not crossed by 1.0 -> 0.5, so those values did not change.
- **Why the tests miss it:** test_metric_weights only checks positions inside bar 1.
- **Fix:** use a half-open interval with tolerance on the lower bound: `b[0] - 1e-9 <= t < b[0] + b[1] - 1e-9`.
  Then add a test asserting `metric_weight(bar2_start) == 1.0`. Afterwards re-run align.py for the YuE2 drafts and
  re-score both pools.

### F2 (medium): compose.py treats `#` as a comment start, which breaks sharps

- **File:** scripts/music_spec/compose.py:54.
- **Code:** `line = raw.split("#", 1)[0].strip()`.
- **Repro:** r03_compose_sharp_comment.py.
  - `key: F#m` produces `K:F` silently.
  - `a:F#4:4` raises `ValueError: Invalid literal for Fraction: 'F'`.
  - `chords: C#m | E` would also be truncated to `C`.
- **Scope:** latent. All six current .lead files use flat keys and flat pitches only.
- **Fix:** treat `#` as a comment only at line start, or when it follows whitespace, e.g. `re.split(r"(?:^|\s)#", raw, 1)[0]`.
  Better still, use a comment marker that cannot appear in a pitch, such as `;` or `//`.

### F3 (medium, latent): G1 does not check line boundaries

- **File:** scripts/music_spec/score_spec.py:47-79.
- **What G1 checks:** the joined syllables per word, and that the number of distinct sidecar lines equals the number of
  lyric lines.
- **What G1 misses:** which syllables are on which line. Yet the sidecar's line index drives a lot of scoring:
  - `line_ends`;
  - the phrase segmentation for `conjunct`, `development`, `literal_repeat`, `chorus_recall` and `monotony`;
  - the G5 breath reset (`a.line != b.line` counts as a breath even with no rest);
  - the G5 leap exemption.
- **Repro:** r04_g1_line_boundaries.py and r04b_g1_line_boundaries_pass.py.
  - Moving 1-3 tokens from line 0 to line 1 still passes every gate, for both en_A and en_s5.
  - `line_ends` changes from 1.0 to 0.875.
  - A bigger move fails only G5, not G1.
- **Fairness:** the author writes their own sidecar, while YuE2's sidecar always follows the lyric file's lines.
  The author pool alone could therefore place breaks to raise `line_ends`, or to reset the breath counter.
- **Current data is clean:** r05_check_existing_line_breaks.py shows every existing sidecar matches the lyric lines.
- **Fix:** in G1, require `first_note.line == lyr.syllables[i].line` for every syllable i.

### F4 (medium): `harmonic_rhythm` counts chords where nobody sings

- **File:** scripts/music_spec/score_spec.py:244-251.
- **Cause:** `changes` counts every chord symbol in the draft, including the first one, but divides by sung bars only.
- **Who it hits:** YuE2 drafts put chords over intro/outro rests (e.g. `"Bb"z16|"Dm7"z16|...`). The author drafts
  have no instrumental bars.
- **Repro:** r06_harmony_rhythm_and_cadence_ends.py. Counting only chords in sung bars:
  - en_s16 goes from rate 2.33 (score 0.67) to 1.83 (score 1.0);
  - ru_s12 goes from 2.59 (score 0.41) to 1.82 (score 1.0).
- **Effect:** these are the two YuE2 drafts that the results doc calls "pulled down" on harmony. Part of that is this
  bug. Winners are unchanged (r16).
- **Fix:** count only changes whose chord time falls in a sung bar, and do not count the first chord as a change.
  Optionally restrict the count to the sung span.

### F5 (medium): `cadence` section ends include pickups and empty sections

- **File:** scripts/music_spec/score_spec.py:260-277.
- **Repro:** r07_cadence_section_ends.py.
  - **Pickup as a section end.** A YuE2 `% intro` that contains only a 1-4-note vocal pickup is scored as a section
    end. en_s5's intro "ends" on the pickup over F and gets the half-cadence credit of 0.5. This affects 10 YuE2 drafts
    (r06 lists them) and no author draft.
  - **Empty section.** A section with no vocal notes (e.g. an outro) makes the previous section's last note be scored
    again.
    - en_s6: the chorus end is counted twice, at 1.0 each.
    - ru_s1: the verse end is scored as 0.5 (not last) and again as 0.0 (last).
- **Fix:** score a section end only when the section contains at least one lyric-line end, or at least N notes.
  Skip sections with no notes of their own (`t0 <= onset < end`).

### F6 (medium): the "best possible" YuE2 alignment is not optimal for the scorer

- **File:** scripts/music_spec/align.py:177-193.
- **Cause:** `gain` is a proxy. Its weights (+w, -0.5w, 0.3w, -0.15 per extra note, ±0.5 for line ends, ...) are not
  the scorer's `stress_fit`, `downbeat_function` and `line_ends`.
- **Repro:** r12_aligner_not_scorer_optimal.py. One-note boundary moves from the stored DP sidecar raise the text mean
  while still passing every gate:
  - en_s1: 0.870 -> 0.890;
  - en_s12: 0.931 -> 0.951;
  - ru_s14: 0.948 -> 0.958;
  - ru_s6: 0.802 -> 0.813.
- **Related (r11):** with F1 fixed, re-alignment lowers ru_s5's text mean from 0.917 to 0.906. The DP does not even
  dominate an older alignment on the scorer.
- **Contradiction:** the design's fairness section says "dynamic programming that *maximises* the text-setting score".
  The code does not do that.
- **Fix:** do one of these:
  - make the DP objective equal the scorer's per-syllable decomposition (stress_fit and downbeat are per-word or
    per-syllable, so they decompose);
  - or follow the DP with a local search scored by `text_scores`;
  - or reword the claim in the design and results docs.

### F7 (medium-low): `stress_fit` tie rule differs from the design

- **File:** scripts/music_spec/score_spec.py:137-143.
- **Cause:** `key = (metric_weight, run duration)` is compared as a tuple, so equal metric weights are decided by
  duration. The design says the stressed syllable must have "the highest metric weight ... Ties count half".
- **Repro:** r08_stress_fit_tiebreak.py, run with the current bar_at.
  - Values change in both directions: en_C 0.853 vs design 0.882, ru_B 0.922 vs 0.859, en_s1 0.735 vs 0.794.
  - This happens in 4 of 6 author drafts and in most YuE2 drafts.
- **Fix:** choose one rule and document it. If duration is meant to be an agogic-accent tie-break, put it in the design.

### F8 (medium-low): melody metrics deviate from the design

- **File:** scripts/music_spec/score_spec.py:186-199.
- **Repro:** r09_melody_design_deviations.py.
  - **`leap_recovery`:** the code uses `abs(i) > 5`, while the design says "a leap above 4 semitones". An unrecovered
    perfect-fourth leap (60 -> 65 -> 67) scores 1.0.
  - **`development`:** for each phrase the code takes the max over the other phrases. The design asks for the mean over
    phrase pairs. On the 3-phrase example: code 0.778, design 0.556. With max, a single similar pair satisfies a phrase.
- **Fix:** align code and design, either way, and say which in the doc.

### F9 (medium-low): compare.py

- **File:** scripts/music_spec/compare.py:44-59 and 75-78.
- **Repro:** r10_compare_issues.py.
  - **(a) `summary` crashes on parse failures.** It raises `KeyError: 'seconds'` when a results file contains a draft
    that failed to parse: `score_spec.main` writes such results without `seconds`. Today every YuE2 draft parses, so
    this is latent.
  - **(b) `onset_f1` is not the YuE2 D.1 rhythm F1.** D.1 works over consecutive onset intervals, in beats, with
    order-preserving one-to-one matching and tolerance min(0.125, 0.25·d) where d is the interval. The code instead:
    - uses absolute onsets from the first note;
    - matches greedily to the nearest unused onset, not in order;
    - takes the tolerance from the note duration, not the interval.

    Results on the repro:
    - The same rhythm after a pickup scores F1 = 0.118, although the interval sequences are identical.
    - The score is asymmetric: f1(c,e) = 1.0 but f1(e,c) = 0.667.

    The results doc calls the figure "rough", but the docstring says it is the D.1 metric.
- **Minor:** pools that list overlapping result files (e.g. N=3 and N=16 JSONs together) would double-count in
  `summary`, because `results +=` does not dedupe while `specs` does. The reproduce command in the doc uses the N=16
  files only, so this did not affect the results.
- **Fix:**
  - (a) use `r.get("seconds")` and skip missing values;
  - (b) implement the IOI F1 with an LCS/DP alignment, or rename the metric.

### F10 (low): smaller correctness issues

All of these are in r13_small_issues.py unless noted.

1. **Key changes are ignored.** spec.py:192 uses `v.keys[0][1]`, and `[K:]` or `K:` key changes inside the score are
   ignored by G3, the cadence and key_drift. A melody that modulates to F# major gets "only 44% of vocal duration in C".
   Latent: no current draft changes key. Fix: make `scale` and `tonic` time-dependent, or fail G0 on key changes.
2. **`m(maj7)` is read as a major chord in `cadence`.** score_spec.py:272 has
   `"maj" not in final.quality`. A final `Am(maj7)` in A minor scores cadence 0.0 instead of 1.0. Fix: use
   `Chord.triad` (spec.py:53) for the minor/major test.
3. **G4 checks only the chord active at bar end.** score_spec.py:94-96. Notes sung before the first chord, inside the
   same bar, pass. Fix: check `chord_at(n.onset)` for each sung note.
4. **G5 checks leaps only within a lyric line.** score_spec.py:104-106. A 19-semitone jump across a line break with no
   rest passes; the design states no exception.
5. **A punctuation-only lyric line creates an empty line.** lyrics.py:76-99. A line like `—` yields an empty
   `lyr.lines` entry and sets `line_end` on the previous syllable again, so G1's line count expects a line nobody can
   sing.
6. **Stale docstring.** corrupt.py:79 `transpose` says "must fail G2"; since d3e7971 it must pass G2 with a negative
   `transpose_to_range`.
7. **Odd chord placement when a bar is split in three.** compose.py:89, `k * bar_units // len(parts)`: a 3-way split
   in 4/4 puts chords at 32nds 0/10/21, off the beat. Integer eighth-durations are truncated by
   `int(Fraction(dur) * 4)` (compose.py:62), so triplet durations silently lose time. This is code reading only, not
   run.
8. **render_preview and lyrics edge cases.** `render` calls `max()` on an empty note list for a draft with no vocal
   notes (render_preview.py:36). `yue2_draft.plain_lyrics` matches header lines with an unstripped `startswith("#")`
   while `parse_lyrics` strips first. Both are code reading only.

### F11 (low): tests and calibration

- **Tests that cannot fail, or miss what they claim:**
  - **`test_metric_weights`** checks only bar 1, so F1 passes.
  - **`test_reference_passes_every_gate`** still asserts stress_fit == 1.0 under F1.
  - **`test_compare_self_similarity_is_one`** is true by construction for any implementation of `onset_f1` that
    matches each note to itself. It would not catch F9(b).
- **Calibration runs on the reference only.** The design says to apply every corruption to "each draft and each
  reference". The tests do it on Silent Night only. r14_calibration_on_drafts.py runs them on all passing drafts and
  gets 18 non-drops, all on YuE2 drafts:
  - `rotate_chords` leaves `cadence` the same or raises it (e.g. en_s2 0.5 -> 0.9);
  - `perturb_pitches` raises en_s4's `chord_tone_fit` from 0.727 to 0.761;
  - `displace` leaves `stress_fit` unchanged on en_s13 and en_s6;
  - rotating ru_s2's alternating i–iv chords leaves `chord_tone_fit` unchanged (r15).

  A low-scoring draft has no room to drop, so the design's "each draft" rule should be "each draft above a baseline".
  Alternatively, assert the drop on the reference plus the author drafts, and report YuE2 non-drops descriptively.

## Plausible, not confirmed

- **6/8 beat length and compound meters.** `metric_weight` treats `d == 8` with n not a multiple of 3 (5/8, 7/8) as a
  single beat per bar (`0.5 * n`). That gives odd weights, but no draft uses those meters.
- **`syncopation` and the barline grid.** `syncopation` computes the next beat on an absolute grid from t = 0. After a
  meter change whose bar length is not a multiple of the beat, the grid is misaligned. ru_s2 has a 3/8 bar between 4/4
  bars, so this can occur in real YuE2 output. I did not measure the effect.
- **Comparing drafts of different lengths.** `seconds` and bar counts include YuE2's instrumental bars. The doc notes
  this. No metric uses them for selection.

## Files written

- exp_output/song_spec/review/subagent-review-scorer.md (this report)
- exp_output/song_spec/review/subagent-review-scorer.progress.md
- exp_output/song_spec/review/repro/r01_bar_at_downbeat.py
- exp_output/song_spec/review/repro/r02_bar_at_impact.py
- exp_output/song_spec/review/repro/r03_compose_sharp_comment.py
- exp_output/song_spec/review/repro/r04_g1_line_boundaries.py
- exp_output/song_spec/review/repro/r04b_g1_line_boundaries_pass.py
- exp_output/song_spec/review/repro/r05_check_existing_line_breaks.py
- exp_output/song_spec/review/repro/r06_harmony_rhythm_and_cadence_ends.py
- exp_output/song_spec/review/repro/r07_cadence_section_ends.py
- exp_output/song_spec/review/repro/r08_stress_fit_tiebreak.py
- exp_output/song_spec/review/repro/r09_melody_design_deviations.py
- exp_output/song_spec/review/repro/r10_compare_issues.py (it writes the scratch inputs
  exp_output/song_spec/review/repro/tmp_r10/broken.abc and res.json)
- exp_output/song_spec/review/repro/r11_realign_after_bar_at_fix.py
- exp_output/song_spec/review/repro/r12_aligner_not_scorer_optimal.py
- exp_output/song_spec/review/repro/r13_small_issues.py
- exp_output/song_spec/review/repro/r14_calibration_on_drafts.py
- exp_output/song_spec/review/repro/r15_ru_s2_chords.py
- exp_output/song_spec/review/repro/r16_winners_with_fixes.py

No web pages were read. Nothing was committed.
