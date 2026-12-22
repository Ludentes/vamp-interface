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

## Fix round 1 (review: refrain differs, chorus 1 not Dorian)

Root cause of the mode gap (written before the code change):
- Harmony stage: `validate_harmony` checks the chord kind against `allowed_kinds` and the cadence, never the chord's pitches against the key's collection. Gb7 (bII7, `tritone_sub`) and Db7 (bVI7, `mediant`) are menu colour chords of modal_soul_jazz by design, so a Dorian vamp with them passed.
- Skeleton and surface stages: a melody note is judged by `note_role` against the chord under it. Db is a chord tone of Db7 and Gb7's neighbours, so the b6 was a "chord_tone"; where it was not, the only test is the non-chord-tone type rule (outside notes are allowed when prepared by step). Nothing asks whether a note of the mode's collection. `KeySpec.pcs` for F dorian is correct (no Db), but only the soft G3 key-fit score in score_spec reads it (a duration share, not a gate).
- So the check saw the key (K:Cm, F dorian, `KeySpec.pcs`) only in score_spec G3 as a ratio, and never as a hard rule per chord or per strong note; a chromatic-chord allowance (menu kinds) covered the chords.
Refrain: the staged plan already has a mechanism: lines with the same group letter share chords, skeleton and (when their stress patterns are the same) rhythm and pitches; a primed letter shares chords/skeleton except the last bar. The model gave the two refrain lines different letters (A' and B'), and nothing asked identical text to share a letter.

Code (TDD, tests in tests/music_spec/test_modal_mode_held.py; the Gb7 vamp and Db-on-a-downbeat tests failed before, KeyError 'harmony' / no violation, pass after; the weak-position Db passes before and after):
- styles.py: `Style.hold_mode` and `Style.refrain_shares_music`, both True only for modal_soul_jazz.
- staged.py: validate_harmony: a reading whose root or third is outside `key.pcs` is a violation; validate_surface: a sung note at weight >= 0.5 (felt position) outside `key.pcs` is a violation, weak positions free; validate_plan: lines with identical words must share one unprimed group letter. No new degree tables (KeySpec.pcs/degree via music21).
- staged_run.py: the brief's style limits name both rules.
- tests/music_spec/test_new_styles.py: the shared DORIAN_VAMP_16 fixture used Db7/Dm7 (A natural); it now uses Bb7/Gm7, in the mode.
- Suite: 1531 passed, 117 skipped, 3 deselected. `style_regression --diff`: no differences.

Fix round 1, recompose (kimi-code/k3.1-pro; the office key still gives the auth error):
- A third small code fix was needed (commit after 40630e4c): the same refrain closes chorus 1 ("closes") and the song ("ends the song"), and the plan check demanded different letters; for modal_soul_jazz refrain lines closing either way may share one letter. Test: test_refrain_closing_a_section_and_the_song_may_share_a_letter.
- Attempts: attempt 2 (archived: exp_output/fundamentals_acceptance/modal/attempt_prefix_review/attempt2_plan_stalled/) stalled in plan on that ending rule; attempt 3 passed (plan restart: plan 2 rounds, harmony 38 then 0, skeleton 12 then 0, rhythm 0, surface 8 then 0). The first draft's files and logs are in attempt_prefix_review/.
- New draft: 16 bars, F dorian, 96 bpm; chords per chorus Fm7 | Bb7 Fm7 | Fm7 | Bb7 Fm7 | ... (all in the mode); melody notes C Ab Bb Eb D C only, so Db, Gb and F# never occur (checked by the validators and by reading the .lead). Both refrains (last line of each chorus) are the same: ум/ка/свет/те/пло/и/звук = C5 Ab4 Bb4 Eb5 C5 Bb4 C5 with the same durations.
- Gates: score_spec pass=True text 1.00 melody 0.87 rhythm 0.68 harmony 1.00 (rhythm fell from 0.90: syncopation 0.5, one repeated rhythmic cell in every line). phrase_check 0/8 flagged; one note: the song ends on C5 (the fifth), not the home note.
- Score stage (--transpose 0): rc 0; soul_jazz_riff: riff_translation_exact 1.0, snare_on_2_4_share 1.0, comp_clashes 0, comp_out_of_range 0, written_tensions 0, guide_tones_missing 0 and guide_tones_blocked 0, written_tensions_blocked 0; vocal range [68, 75].
- Snapshot: the --diff shows only modal_ru_a1.abc lines, all `->`; justified in the *Acceptance* section as replacing the first draft; --write; test_style_regression 7 passed.
- Full suite: 1532 passed, 117 skipped, 3 deselected.
- Concerns: the vamp is now nearly static (Fm7 with Bb7 on bars 2, 4, 6); lines are one repeated 2-bar cell, which is what a refrain-sharing mantra asks for but lowers the rhythm score; the refrain ends on the fifth, not the tonic; the menu colour dominants (bVI7, VI7, bII7) and the bVI7-i cadence remain in the style data but cannot pass in hold_mode.

## Fix round 2 (re-review: #9 dominants, dead menu entries, refrain deadlock)

- Third by interval guessing: `_off_mode_chord_tones` now reads the root from the reading and the third from the parsed chord's own spelling (spec.parse_chord, the first m3 or M3 interval, semitones via music21's Interval), never root+3 before root+4. Tests: D7#9, C7#9, D7, C7 all flagged on the third in F dorian (the #9 variants passed before).
- Dead style data removed from modal_soul_jazz: menu entries bVI7, VI7 and bII7, the bVI7-i cadence, and the kinds mediant and tritone_sub from allowed_kinds (now {"modal"}). mediant and tritone_sub stay in harmony.KINDS and in the other styles (blues, jazz_standard, electro_swing use them; checked by grep). Handbook text (*Modal soul-jazz*, Key and chords) rewritten: mode chords IV7, bVII, ii7, vi; the held-mode rule; the refrain rule. The brief no longer lists colour dominants and its modal line is generic (no hard-coded F dorian notes, which also closes the deferred minor).
- Tests: test_dorian_colour_shape_is_rejected (Fm7 Db7 Dm7 Fm7 gives a harmony violation; was the colour-shape test), test_modal_menu_dominants_keep_their_colour keeps IV7 and VII and asserts Db7/Gb7/D7 are no modal kind, test_profile_data and the two brief tests updated.
- Refrain deadlock: under refrain_shares_music, lines with identical words skip the ending-variant rule entirely (punctuation differences included). Test: refrain ending "," then "." with letters A B A' B passes the plan check.
- Gates: targeted tests passed, then full suite 1534 passed, 117 skipped, 3 deselected. `style_regression --diff`: no differences (the modal draft's entry unchanged). Score stage re-run on the current draft (--transpose 0): rc 0, accompaniment_rules identical to the committed score.json. The current draft passes all five staged validators under the new rules, so no recompose.

## Fix round 3 (re-review 2: refrain that ends the song with a comma, handbook vi)

- Cadence deadlock: in validate_harmony the "comma line mid-section may not close" rule now skips, under refrain_shares_music, a line whose melody letter is the song's final line's letter (it may take the final cadence i-held whatever its punctuation). A comma line that is not the refrain still may not close.
- Test: test_refrain_mid_section_with_a_comma_that_also_ends_the_song (refrain = line 2, mid-section, comma; and line 5, ends the song, comma; letters A B C D B). Before the fix it failed with "line 2 ends with a comma but closes with a i-held"; after, it passes. It replaces last round's deadlock test, whose comma line ended a section and so did not tell old from new.
- Handbook: *Modal soul-jazz* now lists the mode's own chords as IV7 (Bb7), bVII (Eb), ii7 (Gm7) and the half-diminished vi (Dm7b5, Dø7); Dm7 is gone (its A natural is outside F dorian).
- Minor: the duplicate `m21_interval` in staged.py is removed; it uses harmony's `_semitones`.
- Gates: full suite 1534 passed, 117 skipped, 3 deselected; `style_regression --diff`: no differences; the current modal_ru_a1 artifacts pass all five staged validators, so no recompose.
