# b3f_s2

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-23-blues/audio/cover/b3f_s2_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.9 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.563 | pass (>= 0.5) | gate |
| structure | vocal_time_s | 63.28 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 3.4 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.45 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 7.35 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 2.99 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.73 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 70.88 | pass (<= 76.0) | provisional |
| room | decay_ms | 99.8 | pass (<= 400.0) | gate |
| room | decay_ms_late | 82.3 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 9.76 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 4.16 | pass (<= 8.0) | provisional |
| artifacts | clicks | 6 | **FAIL** (<= 3) | provisional |

**Failed:** trailing_silence, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 8: завис киоск и где искать никто не подсказал (garbled, 0.625)
Clicks at: 1.95, 4.49, 8.48, 13.68, 22.82, 27.39 s
Intro 2.99 s, outro 7.88 s, longest vocal gap 3.4 s.
