# cov_modal_k3_s3

`/home/newub/w/vamp-interface/exp_output/fundamentals_acceptance/audio/cover/cov_modal_k3_s3_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.921 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.45 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 38.68 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.43 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.15 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 3.55 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 2.34 | pass (<= 15.0) | gate |
| register | f0_p90_midi | 69.9 | pass (<= 76.0) | provisional |
| room | decay_ms | 34.9 | pass (<= 400.0) | gate |
| room | decay_ms_late | 34.9 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 8.54 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 6.11 | pass (<= 8.0) | provisional |
| artifacts | clicks | 11 | **FAIL** (<= 3) | provisional |

**Failed:** melody_shape, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Clicks at: 1.86, 5.58, 7.42, 9.37, 14.37, 19.37, 22.18, 34.11, 39.37, 42.18, 44.37 s
Intro 2.34 s, outro 7.66 s, longest vocal gap 0.43 s.
