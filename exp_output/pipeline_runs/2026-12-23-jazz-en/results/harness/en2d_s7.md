# en2d_s7

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-23-jazz-en/audio/cover/en2d_s7_00001.flac` (lang en, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.815 | pass (>= 0.7) | gate |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.49 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 50.24 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.94 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.1 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 3.25 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 2.04 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.29 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 71.11 | pass (<= 76.0) | provisional |
| room | decay_ms | 72.3 | pass (<= 400.0) | gate |
| room | decay_ms_late | 49.9 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 6.29 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 3.83 | pass (<= 8.0) | provisional |
| artifacts | clicks | 9 | **FAIL** (<= 3) | provisional |

**Failed:** melody_shape, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 6: videos keep right on rolling each with its story still in it (garbled, 0.583)
Clicks at: 0.89, 5.88, 8.62, 14.96, 17.07, 23.16, 37.71, 45.44, 52.52 s
Intro 2.04 s, outro 6.21 s, longest vocal gap 0.94 s.
