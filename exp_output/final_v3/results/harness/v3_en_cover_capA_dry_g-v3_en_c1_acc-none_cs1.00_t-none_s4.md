# v3_en_cover_capA_dry_g-v3_en_c1_acc-none_cs1.00_t-none_s4

`/home/newub/w/vamp-interface/exp_output/final_v3/audio/cover/v3_en_cover_capA_dry_g-v3_en_c1_acc-none_cs1.00_t-none_s4_00001.flac` (lang en, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.886 | pass (>= 0.7) | gate |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.401 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 161.36 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 2.45 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.85 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 13.05 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 7.46 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -5.7 | **FAIL** (>= -4.0) | provisional |
| register | f0_p90_midi | 67.27 | pass (<= 76.0) | provisional |
| room | decay_ms | 209.5 | pass (<= 400.0) | gate |
| room | decay_ms_late | 656.0 | **FAIL** (<= 400.0) | gate |
| timbre | peak_ringing_db | 15.34 | **FAIL** (<= 12.0) | gate |
| timbre | hf_hnr_db | 5.76 | pass (<= 8.0) | provisional |
| artifacts | clicks | 1 | pass (<= 3) | provisional |

**Failed:** melody_shape, trailing_silence, start_level, reverb_late, metallic_ringing
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 15: one soft touch and rooms awake (garbled, 0.5); 18: all the screens keep on saying im here (garbled, 0.625); 24: umka keeps a light for you (garbled, 0.667)
Clicks at: 15.40 s
Intro 7.46 s, outro 13.1 s, longest vocal gap 2.45 s.
