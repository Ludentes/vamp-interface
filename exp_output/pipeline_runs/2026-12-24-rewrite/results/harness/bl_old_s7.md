# bl_old_s7

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-24-rewrite/audio/cover/bl_old_s7_00001.flac` (lang ru, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.825 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.849 | pass (>= 0.75) | gate |
| melody | notes_readable | 1.0 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 62.55 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 3.62 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.5 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 5.65 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 2.68 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.88 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 69.26 | pass (<= 76.0) | provisional |
| room | decay_ms | 204.5 | pass (<= 400.0) | gate |
| room | decay_ms_late | 321.8 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 6.38 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 8.82 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 10 | **FAIL** (<= 3) | provisional |

**Failed:** trailing_silence, metallic_buzz, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: в, музее, пультов, и, а, орет, этаж, за, за, завис, киоск, завис, киоск, умке. Of these, only written differently (check by ear): музее, пультов, а, киоск
Clicks at: 1.96, 27.39, 31.96, 41.09, 54.13, 54.78, 55.42, 73.04, 75.00, 84.13 s
Intro 2.68 s, outro 7.92 s, longest vocal gap 3.62 s.
