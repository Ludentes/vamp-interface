# b3ph_s6

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-23-blues/audio/cover/b3ph_s6_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.875 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.503 | pass (>= 0.5) | gate |
| structure | vocal_time_s | 61.76 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 3.58 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.2 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 5.3 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 2.7 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -2.14 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 70.96 | pass (<= 76.0) | provisional |
| room | decay_ms | 82.3 | pass (<= 400.0) | gate |
| room | decay_ms_late | 79.8 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 6.59 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 4.75 | pass (<= 8.0) | provisional |
| artifacts | clicks | 7 | **FAIL** (<= 3) | provisional |

**Failed:** trailing_silence, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Clicks at: 2.60, 11.73, 14.88, 22.82, 39.12, 52.82, 93.91 s
Intro 2.7 s, outro 7.85 s, longest vocal gap 3.58 s.
