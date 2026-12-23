# v6hd_s3

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-23-jazz/audio/cover/v6hd_s3_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.91 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.458 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 51.18 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 1.04 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.1 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 3.0 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 2.01 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.21 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 71.2 | pass (<= 76.0) | provisional |
| room | decay_ms | 102.3 | pass (<= 400.0) | gate |
| room | decay_ms_late | 174.6 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 7.78 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 3.77 | pass (<= 8.0) | provisional |
| artifacts | clicks | 5 | **FAIL** (<= 3) | provisional |

**Failed:** melody_shape, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Clicks at: 8.62, 29.52, 54.78, 57.00, 60.71 s
Intro 2.01 s, outro 6.27 s, longest vocal gap 1.04 s.
