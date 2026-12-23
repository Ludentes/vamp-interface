# b3ph_s5

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-23-blues/audio/cover/b3ph_s5_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.85 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.54 | pass (>= 0.5) | gate |
| structure | vocal_time_s | 61.2 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 3.59 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.3 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 5.3 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 3.03 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -2.44 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 70.93 | pass (<= 76.0) | provisional |
| room | decay_ms | 129.7 | pass (<= 400.0) | gate |
| room | decay_ms_late | 117.2 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 8.65 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 4.77 | pass (<= 8.0) | provisional |
| artifacts | clicks | 10 | **FAIL** (<= 3) | provisional |

**Failed:** trailing_silence, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 8: завис киоск и где искать никто не подсказал (garbled, 0.625)
Clicks at: 5.87, 11.08, 13.69, 22.82, 41.08, 43.69, 52.82, 54.78, 60.62, 61.95 s
Intro 3.03 s, outro 7.89 s, longest vocal gap 3.59 s.
