# b3ph_s7

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-23-blues/audio/cover/b3ph_s7_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.863 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.591 | pass (>= 0.5) | gate |
| structure | vocal_time_s | 61.34 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 3.56 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.5 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 5.3 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 3.01 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -2.02 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 70.96 | pass (<= 76.0) | provisional |
| room | decay_ms | 129.7 | pass (<= 400.0) | gate |
| room | decay_ms_late | 139.7 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 7.89 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 4.52 | pass (<= 8.0) | provisional |
| artifacts | clicks | 3 | pass (<= 3) | provisional |

**Failed:** trailing_silence
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 3: нажал на кнопку верхний свет а динозавр орет (garbled, 0.625)
Clicks at: 25.39, 43.69, 79.78 s
Intro 3.01 s, outro 6.76 s, longest vocal gap 3.56 s.
