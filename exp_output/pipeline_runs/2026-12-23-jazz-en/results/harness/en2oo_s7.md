# en2oo_s7

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-23-jazz-en/audio/cover/en2oo_s7_00001.flac` (lang en, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.837 | pass (>= 0.7) | gate |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.505 | pass (>= 0.5) | gate |
| structure | vocal_time_s | 50.25 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.94 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.1 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 3.25 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 2.04 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.36 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 71.09 | pass (<= 76.0) | provisional |
| room | decay_ms | 74.8 | pass (<= 400.0) | gate |
| room | decay_ms_late | 47.4 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 6.28 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 3.77 | pass (<= 8.0) | provisional |
| artifacts | clicks | 7 | **FAIL** (<= 3) | provisional |

**Failed:** clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 6: videos keep right on rolling each with its story still in it (garbled, 0.667)
Clicks at: 0.89, 8.62, 14.96, 17.07, 37.71, 45.44, 52.52 s
Intro 2.04 s, outro 6.21 s, longest vocal gap 0.94 s.
