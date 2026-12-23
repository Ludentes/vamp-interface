# v5sq_s6

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-23-jazz/audio/cover/v5sq_s6_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.91 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.445 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 53.83 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.83 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.6 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 3.75 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 1.76 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -0.99 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 71.07 | pass (<= 76.0) | provisional |
| room | decay_ms | 199.5 | pass (<= 400.0) | gate |
| room | decay_ms_late | 69.8 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 8.54 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 3.47 | pass (<= 8.0) | provisional |
| artifacts | clicks | 4 | **FAIL** (<= 3) | provisional |

**Failed:** melody_shape, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Clicks at: 2.68, 8.62, 37.71, 59.98 s
Intro 1.76 s, outro 6.4 s, longest vocal gap 0.83 s.
