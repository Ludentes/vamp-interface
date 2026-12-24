# bl_old_s4

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-24-rewrite/audio/cover/bl_old_s4_00001.flac` (lang ru, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.85 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.833 | pass (>= 0.75) | gate |
| melody | notes_readable | 1.0 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 62.31 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 3.74 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.5 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 5.5 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 2.62 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.91 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 70.06 | pass (<= 76.0) | provisional |
| room | decay_ms | 102.3 | pass (<= 400.0) | gate |
| room | decay_ms_late | 134.7 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 6.22 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 8.83 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 10 | **FAIL** (<= 3) | provisional |

**Failed:** trailing_silence, metallic_buzz, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: музее, и, а, динозавр, орет, за, этажом, за, завис, киоск, а, умке. Of these, only written differently (check by ear): музее, а, завис, киоск, а
Clicks at: 13.04, 27.39, 33.91, 52.17, 54.78, 56.58, 58.70, 63.91, 65.22, 73.04 s
Intro 2.62 s, outro 7.99 s, longest vocal gap 3.74 s.
