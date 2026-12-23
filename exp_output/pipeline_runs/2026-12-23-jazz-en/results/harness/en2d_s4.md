# en2d_s4

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-23-jazz-en/audio/cover/en2d_s4_00001.flac` (lang en, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.859 | pass (>= 0.7) | gate |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.489 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 52.01 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.69 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.1 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 2.55 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 1.83 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -0.84 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 71.2 | pass (<= 76.0) | provisional |
| room | decay_ms | 204.5 | pass (<= 400.0) | gate |
| room | decay_ms_late | 182.1 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 4.61 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 4.26 | pass (<= 8.0) | provisional |
| artifacts | clicks | 6 | **FAIL** (<= 3) | provisional |

**Failed:** melody_shape, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 6: videos keep right on rolling each with its story still in it (garbled, 0.583)
Clicks at: 0.89, 1.62, 9.07, 45.44, 59.98, 61.35 s
Intro 1.83 s, outro 6.2 s, longest vocal gap 0.69 s.
