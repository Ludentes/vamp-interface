# v6hL_s2

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-23-jazz/audio/cover/v6hL_s2_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.955 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.345 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 53.01 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.86 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.05 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 3.3 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 2.02 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -0.26 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 71.18 | pass (<= 76.0) | provisional |
| room | decay_ms | 92.3 | pass (<= 400.0) | gate |
| room | decay_ms_late | 159.6 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 6.55 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 3.17 | pass (<= 8.0) | provisional |
| artifacts | clicks | 1 | pass (<= 3) | provisional |

**Failed:** melody_shape
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Clicks at: 0.90 s
Intro 2.02 s, outro 6.29 s, longest vocal gap 0.86 s.
