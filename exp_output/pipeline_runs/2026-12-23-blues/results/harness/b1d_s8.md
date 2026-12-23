# b1d_s8

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-23-blues/audio/cover/b1d_s8_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.855 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.574 | pass (>= 0.5) | gate |
| structure | vocal_time_s | 60.97 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 3.52 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.5 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 7.8 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 2.63 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.08 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 73.8 | pass (<= 76.0) | provisional |
| room | decay_ms | 122.2 | pass (<= 400.0) | gate |
| room | decay_ms_late | 129.7 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 10.42 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 5.49 | pass (<= 8.0) | provisional |
| artifacts | clicks | 5 | **FAIL** (<= 3) | provisional |

**Failed:** trailing_silence, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Clicks at: 2.60, 6.51, 43.69, 45.65, 48.25 s
Intro 2.63 s, outro 9.86 s, longest vocal gap 3.52 s.
