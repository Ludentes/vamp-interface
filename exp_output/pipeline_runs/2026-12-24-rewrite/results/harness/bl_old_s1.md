# bl_old_s1

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-24-rewrite/audio/cover/bl_old_s1_00001.flac` (lang ru, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.912 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.865 | pass (>= 0.75) | gate |
| melody | notes_readable | 1.0 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 62.9 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 3.5 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.65 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 5.65 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 2.69 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -2.21 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 70.06 | pass (<= 76.0) | provisional |
| room | decay_ms | 144.7 | pass (<= 400.0) | gate |
| room | decay_ms_late | 182.1 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 7.93 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 9.34 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 9 | **FAIL** (<= 3) | provisional |

**Failed:** trailing_silence, metallic_buzz, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: а, орет, за, за, завис, киоск, а. Of these, only written differently (check by ear): а, завис, киоск, а
Clicks at: 8.92, 13.04, 22.83, 27.39, 31.96, 33.91, 54.78, 56.62, 73.04 s
Intro 2.69 s, outro 7.92 s, longest vocal gap 3.5 s.
