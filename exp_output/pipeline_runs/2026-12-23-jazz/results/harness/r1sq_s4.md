# r1sq_s4

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-23-jazz/audio/cover/r1sq_s4_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.914 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.47 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 52.53 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.66 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.05 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 2.7 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 1.78 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.21 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 71.08 | pass (<= 76.0) | provisional |
| room | decay_ms | 144.7 | pass (<= 400.0) | gate |
| room | decay_ms_late | 114.7 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 7.25 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 4.23 | pass (<= 8.0) | provisional |
| artifacts | clicks | 2 | pass (<= 3) | provisional |

**Failed:** melody_shape
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Clicks at: 0.89, 59.98 s
Intro 1.78 s, outro 6.05 s, longest vocal gap 0.66 s.
