# cov_modal_k3_s7

`/home/newub/w/vamp-interface/exp_output/fundamentals_acceptance/audio/cover/cov_modal_k3_s7_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 1.0 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.486 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 37.7 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.38 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.3 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 2.75 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 2.35 | pass (<= 15.0) | gate |
| register | f0_p90_midi | 69.92 | pass (<= 76.0) | provisional |
| room | decay_ms | 109.8 | pass (<= 400.0) | gate |
| room | decay_ms_late | 109.8 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 9.43 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 6.78 | pass (<= 8.0) | provisional |
| artifacts | clicks | 7 | **FAIL** (<= 3) | provisional |

**Failed:** melody_shape, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Clicks at: 1.55, 14.37, 19.37, 39.37, 39.68, 42.45, 42.49 s
Intro 2.35 s, outro 7.6 s, longest vocal gap 0.38 s.
