# v3_en_cover_dry_g-v3_en_c1_cs1.00_t-none_smoke_s1

`/home/newub/w/vamp-interface/exp_output/final_v3/audio/cover/v3_en_cover_dry_g-v3_en_c1_cs1.00_t-none_smoke_s1_00001.flac` (lang en, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.88 | pass (>= 0.7) | gate |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.346 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 145.11 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 3.35 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.0 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 3.7 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 7.49 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -4.51 | **FAIL** (>= -4.0) | provisional |
| register | f0_p90_midi | 68.99 | pass (<= 76.0) | provisional |
| room | decay_ms | 234.5 | pass (<= 400.0) | gate |
| room | decay_ms_late | 251.9 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 15.01 | **FAIL** (<= 12.0) | gate |
| timbre | hf_hnr_db | 6.21 | pass (<= 8.0) | provisional |
| artifacts | clicks | 1 | pass (<= 3) | provisional |

**Failed:** melody_shape, start_level, metallic_ringing
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 14: every hall the whole day through (garbled, 0.667); 24: umka keeps a light for you (garbled, 0.667)
Clicks at: 85.89 s
Intro 7.49 s, outro 11.45 s, longest vocal gap 3.35 s.
