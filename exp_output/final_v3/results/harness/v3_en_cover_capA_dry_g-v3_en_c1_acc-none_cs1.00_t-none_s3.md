# v3_en_cover_capA_dry_g-v3_en_c1_acc-none_cs1.00_t-none_s3

`/home/newub/w/vamp-interface/exp_output/final_v3/audio/cover/v3_en_cover_capA_dry_g-v3_en_c1_acc-none_cs1.00_t-none_s3_00001.flac` (lang en, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.899 | pass (>= 0.7) | gate |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.331 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 162.11 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 2.1 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.05 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 10.0 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 7.55 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -3.68 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 69.05 | pass (<= 76.0) | provisional |
| room | decay_ms | 244.4 | pass (<= 400.0) | gate |
| room | decay_ms_late | 518.8 | **FAIL** (<= 400.0) | gate |
| timbre | peak_ringing_db | 12.91 | **FAIL** (<= 12.0) | gate |
| timbre | hf_hnr_db | 5.94 | pass (<= 8.0) | provisional |
| artifacts | clicks | 0 | pass (<= 3) | provisional |

**Failed:** melody_shape, trailing_silence, reverb_late, metallic_ringing
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 16: umka keeps the light for you (garbled, 0.667)
Intro 7.55 s, outro 10.7 s, longest vocal gap 2.1 s.
