# Fix progress (review findings on electro-swing-profile)

- started: read findings.md, probes, design (rulings), build report; baseline suite 469 passed, 1 skipped
- finding 1 (push + melisma): fixed in staged.validate_surface (fpos) and Spec.felt_pitch_onsets used by score_spec.harmony_scores; tests in tests/music_spec/test_electro_review.py (2 failed before, 4 guards); suite 475 passed 1 skipped
- finding 2 (plan vs push cap): staged.min_pushes + rhythm_feasible(max_pushes=None default, uncapped search unchanged) + validate_plan song-cap check; tests in test_electro_review.py (2 failed before); test_electro_swing::test_rhythm_feasible_push_only_pattern_via_the_plan now expects the cap violation (its 1-bar plan is the review's scenario); suite 478 passed 1 skipped
- finding 3 (phrase_check func): func read at the felt position; test_phrase_check_reads_the_final_function_at_the_felt_position (failed before)
- finding 4 (unknown style): style_of -> get_style (ValueError with known names) in every validator and assemble; test_unknown_style_in_later_validators_is_a_plain_language_error (failed before). Reviewer probe expected a returned violation; brief asked for ValueError, so that probe still fails by design
- finding 5 (align CLI): argparse, --style, default from sidecar then .lead header; style kept in the rewritten sidecar only when one was chosen/found (plain drafts unchanged); 3 tests (failed before)
- finding 6 (nocturne brief): staged_run.SONGS/song_for; prompt/run/--song default None -> style's description; common-practice brief byte-identical vs 4aed027 (probe brief_unchanged_for_common_practice.py: identical); 2 tests
- suite 488 passed 1 skipped
- finding 7 (score_spec yardsticks): gate G6_pushes only for push styles; chord_tone_fit counts style chord_tones + blue notes over T/D; cadence approach accepts bII7/bVII7 (style roles D, dominant quality). 7 tests (4 failed before, controls passed); suite 492 passed 1 skipped, snapshot unchanged
- finding 8 (nits): Cadence.major_last_qualities + qualities(minor); electro PAC/IAC in a major key accept only maj tonics (minor key unchanged); ø7 extensions +11, b13 (report table); brief lists tonic forms by mode; handbook Electro-swing section and design table updated; 7 tests (4 failed before); test_profile_numbers updated for hdim7; suite 499 passed 1 skipped; CP brief identical vs 4aed027
