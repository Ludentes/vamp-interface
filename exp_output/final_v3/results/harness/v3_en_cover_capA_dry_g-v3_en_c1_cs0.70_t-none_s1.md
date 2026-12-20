# v3_en_cover_capA_dry_g-v3_en_c1_cs0.70_t-none_s1

`/home/newub/w/vamp-interface/exp_output/final_v3/audio/cover/v3_en_cover_capA_dry_g-v3_en_c1_cs0.70_t-none_s1_00001.flac` (lang en, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.867 | pass (>= 0.7) | gate |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.361 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 140.21 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 3.95 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.0 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 3.9 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 7.49 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -4.73 | **FAIL** (>= -4.0) | provisional |
| register | f0_p90_midi | 69.04 | pass (<= 76.0) | provisional |
| room | decay_ms | 184.6 | pass (<= 400.0) | gate |
| room | decay_ms_late | 177.1 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 14.03 | **FAIL** (<= 12.0) | gate |
| timbre | hf_hnr_db | 5.75 | pass (<= 8.0) | provisional |
| artifacts | clicks | 2 | pass (<= 3) | provisional |

**Failed:** melody_shape, start_level, metallic_ringing
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 1: you step inside a quiet room (garbled, 0.5); 24: umka keeps a light for you (garbled, 0.5)
Clicks at: 15.33, 144.72 s
Intro 7.49 s, outro 11.52 s, longest vocal gap 3.95 s.
