# Fix progress (review findings on electro-swing-profile)

- started: read findings.md, probes, design (rulings), build report; baseline suite 469 passed, 1 skipped
- finding 1 (push + melisma): fixed in staged.validate_surface (fpos) and Spec.felt_pitch_onsets used by score_spec.harmony_scores; tests in tests/music_spec/test_electro_review.py (2 failed before, 4 guards); suite 475 passed 1 skipped
- finding 2 (plan vs push cap): staged.min_pushes + rhythm_feasible(max_pushes=None default, uncapped search unchanged) + validate_plan song-cap check; tests in test_electro_review.py (2 failed before); test_electro_swing::test_rhythm_feasible_push_only_pattern_via_the_plan now expects the cap violation (its 1-bar plan is the review's scenario); suite 478 passed 1 skipped
