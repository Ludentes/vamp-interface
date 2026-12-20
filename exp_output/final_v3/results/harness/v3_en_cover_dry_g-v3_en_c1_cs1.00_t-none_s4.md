# v3_en_cover_dry_g-v3_en_c1_cs1.00_t-none_s4

`/home/newub/w/vamp-interface/exp_output/final_v3/audio/cover/v3_en_cover_dry_g-v3_en_c1_cs1.00_t-none_s4_00001.flac` (lang en, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.861 | pass (>= 0.7) | gate |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.29 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 146.15 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 4.01 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.05 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 2.7 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 7.43 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -5.29 | **FAIL** (>= -4.0) | provisional |
| register | f0_p90_midi | 69.84 | pass (<= 76.0) | provisional |
| room | decay_ms | 179.6 | pass (<= 400.0) | gate |
| room | decay_ms_late | 134.7 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 15.86 | **FAIL** (<= 12.0) | gate |
| timbre | hf_hnr_db | 7.52 | pass (<= 8.0) | provisional |
| artifacts | clicks | 5 | **FAIL** (<= 3) | provisional |

**Failed:** melody_shape, start_level, metallic_ringing, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 1: you step inside a quiet room (garbled, 0.5)
Clicks at: 15.33, 23.28, 58.09, 78.04, 86.76 s
Intro 7.43 s, outro 12.43 s, longest vocal gap 4.01 s.
