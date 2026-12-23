# b1d_s1

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-23-blues/audio/cover/b1d_s1_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.867 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.592 | pass (>= 0.5) | gate |
| structure | vocal_time_s | 62.07 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 3.53 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.5 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 7.15 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 2.7 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.05 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 73.77 | pass (<= 76.0) | provisional |
| room | decay_ms | 124.7 | pass (<= 400.0) | gate |
| room | decay_ms_late | 109.8 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 12.3 | **FAIL** (<= 12.0) | gate |
| timbre | hf_hnr_db | 5.6 | pass (<= 8.0) | provisional |
| artifacts | clicks | 14 | **FAIL** (<= 3) | provisional |

**Failed:** trailing_silence, metallic_ringing, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 3: хочу зажечь обычный свет а динозавр орет (garbled, 0.571)
Clicks at: 2.60, 11.73, 13.03, 19.33, 33.90, 40.19, 41.51, 43.03, 54.77, 56.59, 75.64, 79.56, 81.92, 86.08 s
Intro 2.7 s, outro 9.85 s, longest vocal gap 3.53 s.
