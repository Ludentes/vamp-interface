# bl_old_s6

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-24-rewrite/audio/cover/bl_old_s6_00001.flac` (lang ru, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.875 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.865 | pass (>= 0.75) | gate |
| melody | notes_readable | 1.0 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 63.15 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 3.44 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.1 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 5.45 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 2.67 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.92 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 70.86 | pass (<= 76.0) | provisional |
| room | decay_ms | 97.3 | pass (<= 400.0) | gate |
| room | decay_ms_late | 217.0 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 5.72 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 9.33 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 6 | **FAIL** (<= 3) | provisional |

**Failed:** trailing_silence, metallic_buzz, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: в, музее, и, а, за, завис, киоск, киоск, в, умке. Of these, only written differently (check by ear): а, киоск
Lines not found or garbled: 8: завис киоск и где искать никто не подсказал (garbled, 0.625)
Clicks at: 13.04, 22.83, 33.91, 40.19, 73.05, 93.69 s
Intro 2.67 s, outro 7.92 s, longest vocal gap 3.44 s.
