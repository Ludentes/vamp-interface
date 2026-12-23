# b3d_s7

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-23-blues/audio/cover/b3d_s7_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.875 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.528 | pass (>= 0.5) | gate |
| structure | vocal_time_s | 61.91 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 3.58 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 1.25 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 5.75 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 2.97 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -2.65 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 70.9 | pass (<= 76.0) | provisional |
| room | decay_ms | 137.2 | pass (<= 400.0) | gate |
| room | decay_ms_late | 114.7 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 9.66 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 4.37 | pass (<= 8.0) | provisional |
| artifacts | clicks | 11 | **FAIL** (<= 3) | provisional |

**Failed:** trailing_silence, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Clicks at: 5.84, 16.28, 19.12, 25.39, 43.69, 73.04, 75.65, 76.67, 79.78, 81.47, 87.08 s
Intro 2.97 s, outro 7.92 s, longest vocal gap 3.58 s.
