# Review progress
- started: diff read
- styles/staged/score_spec/spec/align/phrase_check/compose diffs read; tests pass 469/1skip; snapshot pre-refactor, unchanged since 4aed027
- guide wrapper probe: old vs new identical for steady/build/none (3 pass)
- probes written: push_melisma (2 fail), plan_ignores_push_cap (1 fail), low_findings (4 fail), tempo_stage_electro (pass, coverage), guide_wrapper_identical (pass)
- findings.md written; final probe run below
exp_output/electro_swing/review/probes/test_push_melisma.py:73: AssertionError
=========================== short test summary info ============================
FAILED exp_output/electro_swing/review/probes/test_low_findings.py::test_phrase_check_final_function_ignores_the_push
FAILED exp_output/electro_swing/review/probes/test_low_findings.py::test_unknown_style_in_later_validators_raises_keyerror
FAILED exp_output/electro_swing/review/probes/test_low_findings.py::test_align_cli_drops_the_drafts_style
FAILED exp_output/electro_swing/review/probes/test_low_findings.py::test_electro_brief_does_not_describe_a_nocturne
FAILED exp_output/electro_swing/review/probes/test_plan_ignores_push_cap.py::test_plan_passes_a_song_the_push_cap_makes_impossible
FAILED exp_output/electro_swing/review/probes/test_push_melisma.py::test_push_style_should_not_judge_a_note_against_a_chord_it_never_sounds_under
FAILED exp_output/electro_swing/review/probes/test_push_melisma.py::test_harmony_scores_same
7 failed, 5 passed in 8.19s
