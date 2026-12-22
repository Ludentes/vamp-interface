# Task 47 report: jazz_standard compose, check, symbolic render (plus final re-review fixes N1, N2, N6)

Status: DONE_WITH_CONCERNS (concerns at the end).

## Part 1: code fixes (commit 877f451d)
- N1 (scripts/music_symbolic/patterns.py, comp_rules + new `_contradicted`): a written tension counts as `written_tensions_blocked` only when the sung semitone neighbour is a chord tone or the chord's own tension. A sung alteration of the same degree (9 vs b9/#9, 11 vs #11, 13 vs b13, 5 vs b5/#5) not in the chord stays a failure.
  - Before: the reviewer's probe (natural 9 over every G7b9) gave `written_tensions_blocked 2`, test failed with `assert 2 == 0` (run before the fix).
  - After: blocked 0, `written_tensions_sounded` < 1.0, `written_tensions_sounded` in rules_broken. A chord-tone neighbour (Eb sung over Cm9) still blocks and does not fail.
- N2 (build.stage_score): the result now starts with `blocked` (all `*_blocked` counts), so the console line (cut at 600 chars) shows them; test asserts it and that guide_tones_missing stays 0.
- N6: tests/music_symbolic/test_final_rereview_fixes.py (9 tests): N1 probe, chord-tone-neighbour control, blocked counts in the build report, late-vocal qc drift (0/30/60/100/200 ms, PASS/PASS/FAIL/FAIL/FAIL), jazz minor outro ivm7-im6 (added Fm7 - Cm6, rules pass).
- Probe kept: exp_output/composer_fundamentals_build/scratch/probe_wrong_tension.py. Score-change doc: section *Final re-review fixes (N1, N2, N6)*.
- Gate: 1518 passed, 117 skipped, 3 deselected. `style_regression --diff`: no differences.

## Part 2: jazz_ru_a1
Lyrics data/song_spec/lyrics/umka_jazz.ru.txt untouched. Song sentence: medium-swing jazz standard, guided museum tour, Umka the museum's control system lighting each hall, bridge = internet drops and kiosks keep playing.

Attempts (all logs under exp_output/fundamentals_acceptance/jazz/):
1. attempt1_no_bridge_key/: full pass (plan 2 rounds, harmony 3, skeleton stalled 3 rounds, restart: plan 2, harmony 1, skeleton 2, rhythm 1, surface 2). But no bridge key was declared (my --song sentence omitted it) and the plan used the free template. Kept as an archive; its artifacts are the base of the final draft.
2. attempt2_aaba32_stalled/: asked for a declared bridge key; the model chose template aaba_32, which gives 8-bar lines (4 lines of 8 bars), while the approved lyrics are eight 4-bar lines. Plan stalled, restart planned 8 lines of 8 bars, rhythm stalled. Evidence: plan_3.violations.json ("the aaba_32 template gives this line 8 bars").
3. attempt3_kimi_auth_error/ and attempt3_resume_stalled/: free template, 4-bar lines. Office key kimi-for-coding returned provider.auth_error mid-run (no plan access); resumed with KIMI_DELEGATE_MODEL=kimi-code/k3.1-pro (subscription) and --reuse. The model again declared no line keys; I added them by hand to the reuse plan (line 5 Bb, line 7 F); the run stalled (surface 1 violation, restart skeleton 3 rounds).
4. staged_a4 (attempt4.log): reuse of attempt 1's artifacts with operator-declared keys on the plan (line 5 key Eb, line 7 key Bb). Stage rounds: plan reuse 0 violations; harmony reuse 3 violations, repaired in 2 rounds; skeleton reuse 2, repaired in 1; rhythm reuse 0; surface reuse 3, repaired in 1. Final: all stages pass, lead written. Model for repairs: kimi-code/k3.1-pro.

Form: 32 bars, key Bb, 120 bpm, 8 lines of 4 bars (A A B A, two lines per section), bridge declared in Eb, return to Bb. Template is "free", not aaba_32 (see concerns).

Gates: score_spec pass=True, text 1.00, melody 0.87, rhythm 0.91, harmony 0.96 (score_spec.txt). phrase_check: 0/8 lines flagged (phrase_check.txt). style_regression --diff: only `drafts .../jazz_ru_a1.abc: added`; appended to *Acceptance* with justification; --write (drafts 87); test_style_regression 7 passed. Full suite 1518 passed, 117 skipped, 3 deselected.

Build (score stage, CPU, --transpose 0): rc 0; MIDI exp_output/fundamentals_acceptance/jazz/build/midi/piano_score.mid; musicxml roundtrip problems none. 36 bars (32 + 2 intro quote + 2 outro Ebmaj7-Bbmaj7). Rules: jazz_swing; bass_on_beat1_share 1.0, beat4_approach_share 1.0, bass_out_of_range 0, comp_clashes 0, comp_out_of_range 0, written_tensions 0 (sounded 1.0, blocked 0), guide_tones_missing 0 (guide_tones_blocked 4), ride_pattern_share 1.0, feel_ratio 1.46, vocal_laid_back_ms 20. Vocal range [58, 72].

## Concerns
- Template is free, not aaba_32: aaba_32 is 4 lines of 8 bars and the approved lyrics are eight 4-bar lines; the form is AABA by line groups and 32 bars. Needs a ruling if the literal template is wanted (it would need lyrics grouped as four 8-bar lines).
- The bridge key was declared by me in the reuse plan (the model never declared one unprompted); the harmony/skeleton/surface were then repaired by the model against the validators.
- Kimi office key lost access mid-run; subscription route used for the final run.
- guide_tones_blocked 4 (reported, not gated).
- Built with --transpose 0.

## Files outside commits
All committed except nothing outstanding; archives of failed attempts are in the jazz log folder (committed).

## Fix round 1 (review I1)
- Change: `_contradicted(x, reading, sung_pcs)` in scripts/music_symbolic/patterns.py now returns true when any sung semitone neighbour of the tension is outside `reading.pcs` (the chord's own pitch set). `_DEGREE_ALTERATIONS` deleted; no hand-rolled degree table.
- Tests: tests/music_symbolic/test_final_rereview_fixes.py, one parametrised test `test_a_sung_neighbour_outside_the_chord_is_a_failure_a_chord_tone_only_blocks` over: natural 9 over 7b9, 13 over b13, 11 over #11, major 3rd over Cm11, b7 over Cmaj13 (all must fail, blocked 0) and b3 over Cm9 (chord tone: blocked, not failed).
- Before the fix (current code, new test only): `2 failed, 4 passed` (major 3rd over m11 and b7 over maj13 failed with `assert 4 == 0`). After: `13 passed` in the file.
- Full suite: `.venv-music/bin/python -I -m pytest tests/music_spec tests/music_symbolic tests/ace_cover -q` -> 1522 passed, 117 skipped, 3 deselected.
- `$PY -m scripts.music_spec.style_regression --diff` -> `no differences`.
- Acceptance drafts rebuilt (score stage, --transpose 0, to scratch dirs, all accompaniment_rules compared with the committed score.json): blues and jazz rc 0, rules identical (comp_clashes 0/0; guide_tones_missing 0, blocked blues 1, jazz 4; written_tensions 0, sounded 1.0, blocked 0).
