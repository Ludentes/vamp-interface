# v6hsq_s8

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-23-jazz/audio/cover/v6hsq_s8_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.866 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.486 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 54.14 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.62 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.05 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 2.95 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 1.77 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.46 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 71.16 | pass (<= 76.0) | provisional |
| room | decay_ms | 59.9 | pass (<= 400.0) | gate |
| room | decay_ms_late | 217.0 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 6.44 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 3.36 | pass (<= 8.0) | provisional |
| artifacts | clicks | 0 | pass (<= 3) | provisional |

**Failed:** melody_shape
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 8: свет экраны все без спешки умка будит весь музей (garbled, 0.667)
Intro 1.77 s, outro 6.28 s, longest vocal gap 0.62 s.
