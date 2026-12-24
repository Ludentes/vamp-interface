# bl_old_s3

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-24-rewrite/audio/cover/bl_old_s3_00001.flac` (lang ru, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.863 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.889 | pass (>= 0.75) | gate |
| melody | notes_readable | 1.0 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 61.54 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 3.51 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.1 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 5.25 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 2.95 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.99 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 70.06 | pass (<= 76.0) | provisional |
| room | decay_ms | 157.1 | pass (<= 400.0) | gate |
| room | decay_ms_late | 227.0 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 5.85 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 8.9 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 12 | **FAIL** (<= 3) | provisional |

**Failed:** trailing_silence, metallic_buzz, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: и, а, динозавр, орет, за, за, завис, киоск, а, киоск, умке. Of these, only written differently (check by ear): а, киоск
Clicks at: 22.83, 31.96, 33.91, 41.09, 54.78, 55.87, 58.70, 63.91, 73.04, 84.13, 84.56, 93.69 s
Intro 2.95 s, outro 7.9 s, longest vocal gap 3.51 s.
