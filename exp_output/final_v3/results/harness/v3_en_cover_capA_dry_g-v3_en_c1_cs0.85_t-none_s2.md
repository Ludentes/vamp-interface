# v3_en_cover_capA_dry_g-v3_en_c1_cs0.85_t-none_s2

`/home/newub/w/vamp-interface/exp_output/final_v3/audio/cover/v3_en_cover_capA_dry_g-v3_en_c1_cs0.85_t-none_s2_00001.flac` (lang en, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.892 | pass (>= 0.7) | gate |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.424 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 150.52 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 2.14 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.0 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 1.55 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 7.49 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -3.6 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 68.98 | pass (<= 76.0) | provisional |
| room | decay_ms | 154.6 | pass (<= 400.0) | gate |
| room | decay_ms_late | 199.5 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 13.85 | **FAIL** (<= 12.0) | gate |
| timbre | hf_hnr_db | 6.71 | pass (<= 8.0) | provisional |
| artifacts | clicks | 3 | pass (<= 3) | provisional |

**Failed:** melody_shape, metallic_ringing
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Clicks at: 87.09, 92.70, 118.09 s
Intro 7.49 s, outro 12.82 s, longest vocal gap 2.14 s.
