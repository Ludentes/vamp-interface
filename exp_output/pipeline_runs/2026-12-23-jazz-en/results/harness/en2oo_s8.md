# en2oo_s8

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-23-jazz-en/audio/cover/en2oo_s8_00001.flac` (lang en, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.88 | pass (>= 0.7) | gate |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.422 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 50.83 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.87 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.1 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 3.0 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 2.03 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.47 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 71.07 | pass (<= 76.0) | provisional |
| room | decay_ms | 92.3 | pass (<= 400.0) | gate |
| room | decay_ms_late | 87.3 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 5.07 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 3.95 | pass (<= 8.0) | provisional |
| artifacts | clicks | 1 | pass (<= 3) | provisional |

**Failed:** melody_shape
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 6: videos keep right on rolling each with its story still in it (garbled, 0.667)
Clicks at: 30.89 s
Intro 2.03 s, outro 6.13 s, longest vocal gap 0.87 s.
