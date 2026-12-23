# b1d_s5

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-23-blues/audio/cover/b1d_s5_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.843 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.576 | pass (>= 0.5) | gate |
| structure | vocal_time_s | 59.82 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 3.61 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.55 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 7.65 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 2.69 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.55 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 73.81 | pass (<= 76.0) | provisional |
| room | decay_ms | 89.8 | pass (<= 400.0) | gate |
| room | decay_ms_late | 84.8 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 10.97 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 5.65 | pass (<= 8.0) | provisional |
| artifacts | clicks | 9 | **FAIL** (<= 3) | provisional |

**Failed:** trailing_silence, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Clicks at: 3.24, 26.06, 28.34, 40.19, 48.26, 69.76, 75.64, 87.12, 88.57 s
Intro 2.69 s, outro 9.87 s, longest vocal gap 3.61 s.
