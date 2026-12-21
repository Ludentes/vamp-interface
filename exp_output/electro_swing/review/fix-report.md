# Fix report: code review of electro-swing-profile

Branch `electro-swing-profile`, worktree `.claude/worktrees/agent-a23331da9437ef919`. Review: `findings.md` (same
folder). Progress log: `fix-progress.md`. Not pushed, not merged.

Suite (`uv run --no-project --with pytest --with pronouncing --with numpy --with music21 --with miditoolkit --with
mido --with librosa --with soundfile --with scipy --with torch python -I -m pytest tests/music_spec
tests/music_symbolic tests/ace_cover -q`): 469 passed and 1 skipped before; 503 passed and 2 skipped after. The new
skip is the mix-stage test, which needs pedalboard and pyloudnorm; with `--with pedalboard --with pyloudnorm` added,
505 passed and none skipped.

Common practice is unchanged. `python -m scripts.music_spec.style_regression` reports identical, and the snapshot
files, `style_regression.py` and `abc_native.py` have no diff against bfada0d. The common-practice brief is
byte-identical to 4aed027 (`exp_output/electro_swing/probes/brief_unchanged_for_common_practice.py`).

Most new tests are in `tests/music_spec/test_electro_review.py`. The build-stage tests are in
`tests/music_symbolic/test_electro_build.py`.

## Commits

| Commit | What |
|---|---|
| aa2e373 | review findings, progress and probes committed |
| 181fd45 | Medium: push plus melisma |
| 42c5391 | Medium: the plan checks the push cap |
| 2e1ad41 | Lows: phrase_check function, unknown style, align `--style`, electro brief |
| e8b65ee | design gap: score_spec uses the style's own yardsticks |
| 043f00d | nits: tonic by key mode, ø7 extensions |
| cde20c5 | song-final push: staged and Spec agree |
| ca5df4f | build tests: rendered stabs, tempo stage, mix stage with drums |
| 953ef77 | handbook wording for the minor-key tonic |

## Medium: a pushed note judged against a chord it never sounds under (melisma)

**Changed.** In `validate_surface`, a pushed syllable's note takes the felt chord only when the next note of any
kind (a melisma note or a syllable, with rests skipped) starts after the felt beat. Otherwise the note is judged at
its onset, for the chord-tone, step, downbeat-dissonance and tendency rules. In score_spec, the new
`Spec.felt_pitch_onsets()` applies the same restriction to `felt_onsets()`, and `harmony_scores` uses it. A
melisma-led push therefore also leaves the "strong" set when its onset is weak.

**Tests.** `test_pushed_note_followed_by_a_melisma_is_judged_at_its_onset_chord` and
`test_harmony_scores_judge_a_melisma_led_push_at_its_onset` failed before the fix. Guards that pass on both sides:

- the common-practice control;
- `test_a_push_that_reaches_the_beat_still_takes_the_felt_chord`, run twice: once with the note held over the beat
  and once with a rest through it;
- `test_harmony_scores_still_use_the_felt_chord_for_a_held_push`.

**Choice.** The rhythm side (stress, weights, the push count) still treats the syllable as pushed. Only the pitch
judgement changed, as the brief asked.

## Medium: the plan stage ignored the push cap

**Changed.**

- `rhythm_feasible` gains `max_pushes`, which defaults to None. With None the search is the old code path, so the
  feasibility snapshot is unchanged.
- The new `min_pushes()` gives the fewest pushes the search needs for a line.
- `validate_plan` sums those minimums over the song. When the total exceeds `max_push_share` of all stressed
  syllables, it flags the plan, names the lines and their counts, and says "give those lines more bars".

**Tests.**

- `test_min_pushes_counts_the_pushes_a_line_cannot_do_without`;
- `test_plan_flags_a_song_the_push_cap_makes_impossible`, the reviewer's scenario: 8 of 16, 50 %. It failed before
  the fix.
- `test_plan_with_few_push_only_lines_passes_the_cap` (control).

**Choices.**

- I used the exact per-line minimum rather than the reviewer's cheaper "one push per push-only line". It is a
  tighter lower bound and is cached.
- Under a cap, a syllable held over its beat counts as pushed whether or not the line needs the push. This matches
  `felt_position`.
- The check runs only when every line already fits. It returns before the section-length check, like the other
  line-fit violations. As a result, `test_electro_swing.py::test_rhythm_feasible_push_only_pattern_via_the_plan`
  (four push-only one-bar lines, 50 %) now expects the cap violation instead of the section-length one. That
  plan is exactly the review's scenario.
- Like `rhythm_feasible` itself, the bound comes from a sufficient search, not an exhaustive one.

## Low: phrase_check read the final function at the onset

**Changed.** `from_spec` reads `chord_at` at the same felt position its weight comes from.

**Test.** `test_phrase_check_reads_the_final_function_at_the_felt_position`, which failed before the fix. Common
practice still gives (0.25, D).

## Low: an unknown style raised KeyError in the later validators

**Changed.** `style_of` calls `get_style`, so every validator and `assemble` raise `ValueError("unknown style 'x';
known: [...]")`. `validate_plan` still returns the same text as a violation.

**Test.** `test_unknown_style_in_later_validators_is_a_plain_language_error`, which failed before the fix.

**Choice.** It raises, as the brief asked, rather than returning a violation as the reviewer's probe expected. So
the probe `test_low_findings.py::test_unknown_style_in_later_validators_raises_keyerror` still fails by design.
`staged_run` already turns a validator exception on a reused stage into a violation.

## Low: the align CLI dropped a draft's style

**Changed.**

- `align.main` uses argparse and takes `--style`.
- The default comes from `draft_style()`: the sidecar's `style`, then the `.lead` file's `style:` header, then
  common practice.
- The chosen style is validated, passed to `align()`, and written into the rewritten sidecar.

**Tests.** Three `test_align_cli_*` tests, all of which failed before the fix: the sidecar style is kept; the lead
sheet's style is read, `--style` overrides it, and an unknown name raises; a plain draft keeps its old sidecar shape.

**Choice.** When no style is found anywhere, the sidecar gets no `style` key. This keeps plain common-practice
drafts byte-identical.

## Low: the electro brief described a Chopin nocturne

**Changed.**

- `staged_run.SONGS` and `song_for(style)` hold the default description per style. An unknown future style gets a
  neutral sentence that names the style.
- `prompt()`, `run()` and `--song` default to None and resolve from the style.
- Common practice keeps `SONG` exactly.

**Tests.**

- `test_electro_brief_does_not_describe_a_nocturne` failed before the fix.
- `test_common_practice_brief_keeps_the_nocturne_description`;
- the 4aed027 brief probe reports identical.

## Design gap: score_spec scored electro with common-practice yardsticks

**Changed.** Each change applies only when the style enables it.

- **Push cap:** a new gate, `G6_pushes`, exists only for styles with pushes, so common practice keeps its gate keys.
  It fails when pushed stressed syllables / stressed syllables > `max_push_share`, which makes `pass` false.
- **chord_tone_fit:** counts `st.chord_tones(c)`, which includes the extensions by quality. It also counts blue
  notes over T and D role chords, the stage validator's rule. For common practice this is exactly `c.pcs`.
- **cadence:** the approach also accepts a dominant-quality chord on any other root the style's roles mark D
  (bII7 and bVII7 for electro_swing). V and IV are accepted as before.

**Tests.**

- `test_score_spec_gate_enforces_the_push_cap`;
- `test_chord_tone_fit_counts_the_styles_extensions_and_blue_notes`, with D over C and Eb over C;
- `test_chord_tone_fit_blue_note_over_a_predominant_is_still_a_miss` (control);
- `test_cadence_score_accepts_the_styles_dominant_approaches`: Db7 and Bb7 score 1.0 under electro; a Db triad
  scores 0.7; G7 scores 1.0 in both styles.

Four of these failed before the fix.

## Nits

**Changed.**

- `Cadence.major_last_qualities` and `Cadence.qualities(minor)` added. Electro PAC and IAC in a major key accept
  only `maj` tonics (I, I6, I6/9, Imaj7), so Cm7, Cm and Cm6 no longer close C major. Minor keys are unchanged.
- ø7 (`hdim7`) gets +11 and b13 (intervals 5 and 8), from the research report's table: *chord tones by quality:
  ... ø7: +11, b13*.
- The brief lists the tonic forms by mode.
- The handbook's *Electro-swing* section and the design table were updated to match. The handbook also notes the
  melisma exception to the felt chord.

**Tests.** `test_a_minor_tonic_does_not_close_a_major_key` (3 cases) and
`test_half_diminished_extensions_from_the_research_table` failed before the fix. `test_minor_tonics_close_a_minor_key`
(3 cases) is a control. `test_electro_swing.py::test_profile_numbers` was updated for `hdim7`.

**Choice.** Minor keys still accept a major tonic (I6 and the rest), as before. The design's "V7–I6" ending reads as
permitted, and the brief asked only about the major-key case.

## Missing tests

**Push on the song's final syllable.** I chose the design's intent: the song's last syllable is never pushed onto a
beat at or after the song's end. No beat follows the song, so nothing is held over one. This matches
`rhythm_feasible`, which already treated a line's last syllable that way.

- Before: staged weighed such a push as a downbeat, 1.0, through `pos % bar`. Spec weighed it as a beat, 0.5.
- Now: the song's end stands in for the next onset in `validate_rhythm`, `validate_surface`, `Spec.felt_onsets` (new
  `Spec.end`) and `align`.
- Tests: `test_song_final_syllable_is_not_pushed_past_the_end_in_staged` and `..._in_spec` failed before the fix.
  `test_song_final_push_inside_the_last_bar_still_counts` is a control.

**Tempo stage for electro.** The reviewer's probe moved to `test_electro_build.py::test_tempo_stage_is_flat_without_pedal`.

**Mix stage with drums.** `test_mix_stage_mixes_the_drum_stem_6_lu_under_the_vocal` covers it. It runs score,
perform, tempo and `stage_mix` with stand-in vocal (noise over the sung region) and piano (a quiet sine) renders. It
checks:

- the drum stem file exists and is listed in the log's outputs;
- `drums_gain_db` is set and `vocal_over_drums_lu` is 6;
- the stem measures 6 LU under the processed vocal over the sung region, within 0.2.

It skips without pedalboard, pyloudnorm or ffmpeg. With them it passes.

**Unknown style in the later validators.** Covered by the test above.

**Tautological stab-clash test.** Replaced by `test_electro_build.py::test_rendered_stabs_do_not_clash_with_the_melody`,
on en_S2, ru_S3 and en_s5.

- It reads the stabs from the rendered `piano_score.mid`: notes on the "and" of 2 and 4. It removes the piano's own
  melody notes and, on the "and" of 4, the bass note, found by the chord root and its length because stabs can sit
  below the bass.
- It checks them against the melody as sung (`Song.vocal` plus the piano melody) over the whole stab. It uses its
  own interval set {1, 11, 13} and its own 3-semitone gap.
- It tolerates the build's own "accompaniment rules broken" error, because the MIDI is written before that check
  and the test judges the MIDI alone.
- Mutation check: removing the clash filter in `accomp.electro_swing` makes all three cases fail on the test's own
  assertions. Dropping only the gap condition from the filter does not, because `voicing()` already caps the top at
  the melody minus the gap.
- The old test was removed from `test_electro_texture.py`, with a pointer comment.

**What I found while writing it.** The written melody is not the right reference. The vocal render cuts notes for
breaths: en_S2's B3 at q14–16 is sung only to q15.5, and the stab at q15.5 doubles that B3 while it is silent. Judged
against the sung vocal there is no clash, so this is intended behaviour, not a bug.

## Not done, and other notes

- The reviewer's Info finding (assemble writes `style: common_practice` into lead sheets) is intended. It is left
  as is.
- No independent code review of these fixes has been run yet. The project's standing rule asks for one before the
  work counts as done.
- The project env still does not build, so every run used the `--no-project` line.

## Files written outside the commits

- Scratch probes used to locate the stabs in the MIDI and to debug the q15.5 case. They are superseded by the
  committed test:
  - `/tmp/claude-1000/s/252943243175/scratchpad/stab_probe.py`
  - `/tmp/claude-1000/s/252943243175/scratchpad/stab_dbg.py`
  - their output folders next to them
- `/tmp/claude-1000/s/252943243175/scratchpad/accomp.orig.py`: the backup used for the mutation check.
  `accomp.py` was restored and has no diff.
