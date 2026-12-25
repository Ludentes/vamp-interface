# dm_dcw_s8

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-25-demon-yardstick/audio/dm_dcw_s8.flac` (lang ru, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.924 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.841 | pass (>= 0.75) | gate |
| melody | notes_readable | 1.0 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 62.57 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 3.6 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.15 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 5.4 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 2.69 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -2.02 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 70.86 | pass (<= 76.0) | provisional |
| room | decay_ms | 144.7 | pass (<= 400.0) | gate |
| room | decay_ms_late | 149.7 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 6.42 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 11.74 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 4 | **FAIL** (<= 3) | provisional |

**Failed:** trailing_silence, metallic_buzz, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: а, динозавр, орет, никто, подсказал, никто. Of these, only written differently (check by ear): а, динозавр
Lines not found or garbled: 7: погас экран какой экран никто не подсказал (garbled, 0.571)
Clicks at: 22.82, 31.96, 69.12, 86.48 s
Intro 2.69 s, outro 7.9 s, longest vocal gap 3.6 s.
