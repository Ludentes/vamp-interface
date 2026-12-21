# Composer fundamentals build: progress (slice 1, harmony)

One line per finished task: date, task, commit, tests, what was written outside commits.

- 2026-12-21 Task 1 guard: 9a84778a; test_theory_env + test_style_regression 7 passed; outside commits: none (task01_diff.txt committed)
- 2026-12-21 Task 2 handbook process fix: 211a9985; grep 'is a High finding' = 1; outside commits: none
- 2026-12-21 Task 3 KeySpec: 6936aaee; test_harmony+test_theory_boundary 37 passed; scratch probe exp_output/composer_fundamentals_build/scratch/probe_t3_keys.py
- 2026-12-21 Task 4 chord spelling: 9d01a8c0; test_chord_spelling + test_scorer 215 passed; outside commits: none
- 2026-12-21 Task 5 analyse core: 03578ea2; test_harmony + test_styles 82 passed; scratch probe scratch/probe_t5_functions.py
- 2026-12-21 Task 6 applied/tritone/backdoor: d22f4828; test_harmony 59 passed
- 2026-12-21 Task 7 chromatic kinds: e1580ad3; test_harmony 74 passed
- 2026-12-21 Task 8 cadence patterns: e6f5d7b3; music_spec 503 passed; snapshot: 5 cadence rises (held tonics), no verdict change; outside commits: scratch/debug_t8_cadence.py, scratch/task08_diff_v1.txt (pre-fix diff), scratch/electro_brief_before.txt
- 2026-12-21 Task 9 melody rules: e5934a9e; test_harmony_melody 16 passed
- 2026-12-21 Task 10 keys per section: 2bf4b2dc; music_spec 527 passed; snapshot unchanged; test_g0_rejects_key_change rewritten (ledger)
- 2026-12-21 Task 11 scorers on readings: b822de9e; music_spec+music_symbolic 749 passed; snapshot +85 outer_parallels (held out); test_scorer Song calls moved to KeySpec
- 2026-12-21 Task 12 renderer on KeySpec: 54234d1b; music_symbolic+ace_cover 266 passed; v3 builds identical; test_symbolic transpose test moved to KeySpec
- 2026-12-21 Task 13 validators on readings: f0aa712f; music_spec+music_symbolic 774 passed; snapshot unchanged; 8 test changes listed in ledger
- 2026-12-21 Task 14 When in Rome subset: 317c3c95; test_harmony_corpus 2 passed; rates applied 0.464 / mixture 0.812 / aug6 0.300 / all 0.561, FLOOR 0.56; fixture = 6 CC BY-SA lieder (14 fetched files excluded for licence, kept in docs/research/sources archive); outside commits: scratch/corpus_run.txt
- 2026-12-21 Task 15 theory as algebra: 89bd9a98; test_theory_properties 236 passed, 34 skipped (double accidentals); no harmony change needed
- 2026-12-21 Task 16 MusicXML keys + readings round trip: 1c4871c2; test_roundtrip 3 passed, music_symbolic 230 passed; roundtrip_readings count on 10 v3 + 3 electro drafts = 0 (switching to raising is a later decision)
- 2026-12-21 Task 17 harmony slice score-change report + SLICE GATE: full suite (music_spec, music_symbolic, ace_cover) 1052 passed, 34 skipped (theory-property double-accidental cases) in 36.9 s; --table/--diff against 41308488 written to the ledger (98 diff lines, all justified); outside commits: scratch/slice1_table.md, scratch/slice1_diff.txt
- 2026-12-21 Review fix round 1 (Important 1-4, T3, T13): see commit; covering tests RED 29 failed on bc6bd5a3, GREEN; full suite 1197 passed, 117 skipped; snapshot no differences; corpus 0.694, FLOOR 0.69; outside commits: scratch/fix1_diff.txt, scratch/corpus_run_fix1.txt
- 2026-12-21 Task 18 meter.Metre: 63d88c0f; test_meter 58 passed; outside commits: scratch/t18_old_grids.py (generator of OLD_GRIDS from the pre-Task-19 Spec.metric_weight)
- 2026-12-21 Task 19 callers moved to meter: 40ba459d; music_spec 990 passed; --diff no differences; also fixed exp_output/final_v3/scripts/stress_check.py (staged.weight caller); outside commits: none
- 2026-12-21 Task 20 syncopation: 99316ec5; test_syncopation 10 passed; --diff no differences; also exp_output/final_v3/scripts/probe_facts.py moved to st.syncopation.*; outside commits: none
- 2026-12-21 Task 21 grouped meters through plan/lead/sidecar: 15dac343; test_meter_staged 7 passed; --diff no differences; build_song end-to-end groups test deferred to Task 24 (renderer still 4/4-only here), _shift_spec tested now; outside commits: none
- 2026-12-21 Task 22 triplets: 8abafc62; test_meter_staged 15 passed; --diff no differences; midi_io unchanged (round(float*480) already exact); outside commits: none
- 2026-12-21 Task 23 pickups + Style.form: 38395877; test_meter_staged 22 passed; --diff no differences; outside commits: none
- 2026-12-21 Task 24 renderer any meter + MIDI time signatures: e158937c; test_meter_render 9 passed; stages_audio.py passes bars to write_vocal_midi (code only, no runs); outside commits: scratch/t24_midi_hashes.py (hash capture at 38395877)
- 2026-12-21 Task 25 meter through guide/caption/ACE drivers: 7181a07e; tests/ace_cover 41 passed; no ACE run
- 2026-12-21 Task 26 meter properties + round trip groups + handbook rows: c15ed4d8; music_spec+music_symbolic 1294 passed
- 2026-12-21 Task 27 meter score-change report + slice gate: --diff --against f83a9d5e no differences; gate 1335 passed, 117 skipped in 38.4s
- 2026-12-21 Task 28 Style as data: fabd2c5f; test_style_data 8 passed; music_spec+music_symbolic 1302 passed; --diff no differences; outside commits: none
- 2026-12-21 Task 29 validators read style fields: 114789f7; test_style_rules 15 passed; music_spec+music_symbolic 1317 passed; --diff no differences; outside commits: none
- 2026-12-21 Task 30 form templates: 54095072; test_form 12 passed; music_spec+music_symbolic 1330 passed; --diff no differences; outside commits: none
- 2026-12-21 Task 31 new profiles: c78fc7a4; test_new_styles 15 passed; --diff no differences; outside commits: scratch/t31_iterate.py (fixture iteration driver)
- 2026-12-21 Task 32 briefs + handbook: e56a22bb; test_briefs 8 passed; --diff no differences; nothing fetched (URLs in commit body)
- 2026-12-21 Task 33 (partitura tension curve): DEFERRED per the slice-3 brief; not run
- 2026-12-21 Task 34 score-change doc (Style and form slice): --diff/--table vs c8f97bdd no differences; gate 1396 passed, 117 skipped (scratch/t34_gate.txt)
- 2026-12-21 Slice 3 fix round 1: 922d7d9e; covering 209 passed; gate 1409 passed, 117 skipped; --diff no differences; outside commits: scratch/fix1_iterate.py
