# v3_en_cover_dry_g-v3_en_c1_cs0.70_t-none_s4

`/home/newub/w/vamp-interface/exp_output/final_v3/audio/cover/v3_en_cover_dry_g-v3_en_c1_cs0.70_t-none_s4_00001.flac` (lang en, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.842 | pass (>= 0.7) | gate |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.311 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 141.19 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 4.04 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.2 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 2.75 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 7.44 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -5.71 | **FAIL** (>= -4.0) | provisional |
| register | f0_p90_midi | 69.92 | pass (<= 76.0) | provisional |
| room | decay_ms | 222.0 | pass (<= 400.0) | gate |
| room | decay_ms_late | 309.3 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 16.42 | **FAIL** (<= 12.0) | gate |
| timbre | hf_hnr_db | 7.4 | pass (<= 8.0) | provisional |
| artifacts | clicks | 1 | pass (<= 3) | provisional |

**Failed:** melody_shape, start_level, metallic_ringing
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 1: you step inside a quiet room (garbled, 0.5); 18: all the screens keep on saying im here (garbled, 0.625)
Clicks at: 69.97 s
Intro 7.44 s, outro 12.42 s, longest vocal gap 4.04 s.
