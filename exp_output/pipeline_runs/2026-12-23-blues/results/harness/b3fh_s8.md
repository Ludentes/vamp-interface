# b3fh_s8

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-23-blues/audio/cover/b3fh_s8_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.887 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.406 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 62.79 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 3.4 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.5 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 5.6 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 3.01 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -2.36 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 70.81 | pass (<= 76.0) | provisional |
| room | decay_ms | 154.6 | pass (<= 400.0) | gate |
| room | decay_ms_late | 187.1 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 8.38 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 4.36 | pass (<= 8.0) | provisional |
| artifacts | clicks | 4 | **FAIL** (<= 3) | provisional |

**Failed:** melody_shape, trailing_silence, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Clicks at: 3.88, 16.95, 52.82, 69.33 s
Intro 3.01 s, outro 7.76 s, longest vocal gap 3.4 s.
