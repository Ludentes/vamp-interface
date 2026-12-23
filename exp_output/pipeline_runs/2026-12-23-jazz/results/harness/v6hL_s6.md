# v6hL_s6

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-23-jazz/audio/cover/v6hL_s6_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.896 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.487 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 52.17 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 1.12 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.5 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 3.75 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 0.73 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.33 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 71.19 | pass (<= 76.0) | provisional |
| room | decay_ms | 197.1 | pass (<= 400.0) | gate |
| room | decay_ms_late | 84.8 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 7.67 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 4.04 | pass (<= 8.0) | provisional |
| artifacts | clicks | 7 | **FAIL** (<= 3) | provisional |

**Failed:** melody_shape, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Clicks at: 2.68, 8.62, 20.44, 23.16, 52.26, 59.31, 60.44 s
Intro 0.73 s, outro 6.39 s, longest vocal gap 1.12 s.
