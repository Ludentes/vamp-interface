# v5d_s8

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-23-jazz/audio/cover/v5d_s8_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.821 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.461 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 52.54 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.84 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.15 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 3.05 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 2.03 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.92 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 71.29 | pass (<= 76.0) | provisional |
| room | decay_ms | 154.6 | pass (<= 400.0) | gate |
| room | decay_ms_late | 209.5 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 6.8 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 2.79 | pass (<= 8.0) | provisional |
| artifacts | clicks | 2 | pass (<= 3) | provisional |

**Failed:** melody_shape
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Clicks at: 2.05, 5.84 s
Intro 2.03 s, outro 6.2 s, longest vocal gap 0.84 s.
