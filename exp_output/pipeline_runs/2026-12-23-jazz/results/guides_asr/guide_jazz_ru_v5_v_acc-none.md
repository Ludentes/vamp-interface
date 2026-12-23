# guide_jazz_ru_v5_v_acc-none

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-23-jazz/guides/jazz_ru_v5_v_acc-none_full_guide.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.925 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.457 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 51.31 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.86 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.75 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 6.3 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 1.86 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.66 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 71.36 | pass (<= 76.0) | provisional |
| room | decay_ms | 49.9 | pass (<= 400.0) | gate |
| room | decay_ms_late | 57.4 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 7.62 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 6.24 | pass (<= 8.0) | provisional |
| artifacts | clicks | 14 | **FAIL** (<= 3) | provisional |

**Failed:** melody_shape, trailing_silence, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Clicks at: 3.19, 6.68, 11.17, 14.37, 16.63, 19.36, 25.29, 29.09, 29.52, 35.83, 43.60, 46.83, 53.45, 53.58 s
Intro 1.86 s, outro 6.31 s, longest vocal gap 0.86 s.
