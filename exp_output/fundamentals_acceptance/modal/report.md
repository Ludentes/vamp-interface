# Task 50 report: modal soul-jazz compose, check, symbolic render

Status: DONE_WITH_CONCERNS (concerns at the end).

Draft modal_ru_a1 (data/song_spec/drafts/fundamentals/modal_ru_a1.{abc,lead,lyrics.json}); lyrics umka_modal.ru.txt untouched.

Staged run: 1 attempt (after the office-key auth error), kimi-code/k3.1-pro via KIMI_DELEGATE_MODEL. Stage rounds: plan 6 violations then 0 (2 rounds); harmony 0; skeleton 3 then 0; rhythm 3 then 0; surface 0. All pass. The first start with the office key kimi-for-coding failed at once with provider.auth_error (log attempt1_office_key_auth_error.log).

Form: 16 bars, 4/4, key F dorian (declared; abc K:Cm, same signature), 100 bpm, 2 chorus sections, 8 lines of 2 bars. Template: free. The model planned groups A A A A' B B B B' (the vamp_16_aabb template is 4 lines of 4 bars, the approved lyrics are 8 short lines; I did not stall on it: the staged run passed with a free plan, so no archive of a stalled template attempt exists). Chords: chorus1 Fm7 Gb7 | Db7 Fm7 (vamp), chorus2 Fm7 D7 | Bb7 Fm7. Riff: default soul_jazz_riff (no riff: declared).

Gates: score_spec pass=True, text 1.00, melody 0.84, rhythm 0.90, harmony 0.86. phrase_check 0/8 lines flagged. style_regression --diff: only `drafts .../modal_ru_a1.abc: added`; appended under *Acceptance* with justification, then --write (drafts 88). test_style_regression 7 passed. Full suite 1522 passed, 117 skipped, 3 deselected.

Build (score stage, CPU, --transpose 0): rc 0; MIDI build/midi/piano_score.mid; 20 bars (16 + 2 intro quote + 2 outro Fm7). Texture soul_jazz_riff: riff_pieces 34, riff_translation_exact 1.0, snare_on_2_4_share 1.0, comp_clashes 0, comp_out_of_range 0, written_tensions 0 (sounded 1.0, blocked 0), guide_tones_missing 0 (guide_tones_blocked 3), vocal_laid_back_ms 0.0. No rules broken.
Vocal range [68, 77] (Ab4 to F5), vocal throughout.

Section markers: abc and lead carry `% chorus1` and `% chorus2`, matching the lyrics' [chorus1]/[chorus2]; no merge (the 4+4 line pairs inside each chorus are not marked separately, as in the lyrics).

## Concerns
- Template is free (A A A A' B B B B' groups of 2-bar lines), not literal vamp_16_aabb; needs a ruling if the template is wanted.
- The A/B grouping is the model's and is not pairs AABB exactly (primed lines).
- guide_tones_blocked 3 (reported, not gated); built with --transpose 0.
- Vocal sits high (68-77) at --transpose 0.

## Files outside commits
None; logs under exp_output/fundamentals_acceptance/modal/ (attempt logs, staged/, score_spec, phrase_check, build, style_diff, pytest) are committed.
