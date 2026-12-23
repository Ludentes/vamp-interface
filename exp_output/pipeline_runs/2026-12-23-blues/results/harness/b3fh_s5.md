# b3fh_s5

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-23-blues/audio/cover/b3fh_s5_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.887 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.459 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 60.95 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 3.61 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.45 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 5.35 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 3.01 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -2.35 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 70.88 | pass (<= 76.0) | provisional |
| room | decay_ms | 124.7 | pass (<= 400.0) | gate |
| room | decay_ms_late | 107.3 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 8.32 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 5.05 | pass (<= 8.0) | provisional |
| artifacts | clicks | 11 | **FAIL** (<= 3) | provisional |

**Failed:** melody_shape, trailing_silence, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Clicks at: 11.08, 20.21, 22.82, 27.39, 43.69, 52.82, 54.78, 61.95, 73.04, 77.56, 84.78 s
Intro 3.01 s, outro 7.89 s, longest vocal gap 3.61 s.
