# bl_old_s8

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-24-rewrite/audio/cover/bl_old_s8_00001.flac` (lang ru, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.863 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.864 | pass (>= 0.75) | gate |
| melody | notes_readable | 0.992 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 60.86 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 3.83 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.45 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 5.5 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 2.71 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -2.23 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 69.86 | pass (<= 76.0) | provisional |
| room | decay_ms | 189.6 | pass (<= 400.0) | gate |
| room | decay_ms_late | 232.0 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 9.37 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 8.38 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 6 | **FAIL** (<= 3) | provisional |

**Failed:** trailing_silence, metallic_buzz, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: в, и, а, динозавр, орет, за, за, завис, киоск, а, киоск. Of these, only written differently (check by ear): а, динозавр, киоск, а
Clicks at: 20.09, 22.83, 31.96, 41.09, 54.78, 87.08 s
Intro 2.71 s, outro 7.95 s, longest vocal gap 3.83 s.
