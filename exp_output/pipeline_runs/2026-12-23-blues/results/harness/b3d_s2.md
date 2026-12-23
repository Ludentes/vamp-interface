# b3d_s2

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-23-blues/audio/cover/b3d_s2_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.925 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.512 | pass (>= 0.5) | gate |
| structure | vocal_time_s | 62.66 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 3.56 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.55 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 8.05 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 2.99 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.79 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 70.85 | pass (<= 76.0) | provisional |
| room | decay_ms | 119.7 | pass (<= 400.0) | gate |
| room | decay_ms_late | 104.8 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 8.08 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 4.02 | pass (<= 8.0) | provisional |
| artifacts | clicks | 9 | **FAIL** (<= 3) | provisional |

**Failed:** trailing_silence, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Clicks at: 13.68, 22.82, 27.39, 33.91, 43.69, 48.67, 54.78, 70.44, 84.56 s
Intro 2.99 s, outro 8.02 s, longest vocal gap 3.56 s.
