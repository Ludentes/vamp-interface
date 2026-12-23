# r1v_s8

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-23-jazz/audio/cover/r1v_s8_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.957 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.489 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 50.9 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.79 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.7 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 6.25 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 2.08 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.75 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 71.08 | pass (<= 76.0) | provisional |
| room | decay_ms | 114.7 | pass (<= 400.0) | gate |
| room | decay_ms_late | 102.3 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 6.77 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 5.54 | pass (<= 8.0) | provisional |
| artifacts | clicks | 2 | pass (<= 3) | provisional |

**Failed:** melody_shape, trailing_silence
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Clicks at: 25.90, 36.13 s
Intro 2.08 s, outro 6.25 s, longest vocal gap 0.79 s.
