# b1d_s3

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-23-blues/audio/cover/b1d_s3_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.855 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.593 | pass (>= 0.5) | gate |
| structure | vocal_time_s | 60.34 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 3.5 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.5 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 7.9 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 2.94 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.28 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 73.82 | pass (<= 76.0) | provisional |
| room | decay_ms | 109.8 | pass (<= 400.0) | gate |
| room | decay_ms_late | 119.7 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 12.17 | **FAIL** (<= 12.0) | gate |
| timbre | hf_hnr_db | 6.09 | pass (<= 8.0) | provisional |
| artifacts | clicks | 8 | **FAIL** (<= 3) | provisional |

**Failed:** trailing_silence, metallic_ringing, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 3: хочу зажечь обычный свет а динозавр орет (garbled, 0.571)
Clicks at: 2.60, 13.69, 33.90, 43.69, 54.77, 55.38, 73.03, 75.64 s
Intro 2.94 s, outro 9.84 s, longest vocal gap 3.5 s.
