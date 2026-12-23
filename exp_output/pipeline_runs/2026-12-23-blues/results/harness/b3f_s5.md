# b3f_s5

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-23-blues/audio/cover/b3f_s5_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.887 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.507 | pass (>= 0.5) | gate |
| structure | vocal_time_s | 61.41 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 3.56 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.45 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 5.45 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 3.0 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -2.3 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 70.89 | pass (<= 76.0) | provisional |
| room | decay_ms | 134.7 | pass (<= 400.0) | gate |
| room | decay_ms_late | 112.2 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 7.62 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 4.25 | pass (<= 8.0) | provisional |
| artifacts | clicks | 14 | **FAIL** (<= 3) | provisional |

**Failed:** trailing_silence, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 8: завис киоск и где искать никто не подсказал (garbled, 0.625)
Clicks at: 1.95, 5.84, 8.47, 11.08, 13.69, 20.21, 22.82, 31.95, 43.69, 52.82, 61.95, 71.08, 77.56, 84.78 s
Intro 3.0 s, outro 7.89 s, longest vocal gap 3.56 s.
