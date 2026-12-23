# b3d_s4

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-23-blues/audio/cover/b3d_s4_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.875 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.378 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 61.12 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 3.57 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.7 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 5.6 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 2.97 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.72 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 70.9 | pass (<= 76.0) | provisional |
| room | decay_ms | 144.7 | pass (<= 400.0) | gate |
| room | decay_ms_late | 199.5 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 8.58 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 4.41 | pass (<= 8.0) | provisional |
| artifacts | clicks | 8 | **FAIL** (<= 3) | provisional |

**Failed:** melody_shape, trailing_silence, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Clicks at: 16.95, 27.30, 27.39, 43.69, 54.78, 55.41, 75.65, 81.92 s
Intro 2.97 s, outro 7.94 s, longest vocal gap 3.57 s.
