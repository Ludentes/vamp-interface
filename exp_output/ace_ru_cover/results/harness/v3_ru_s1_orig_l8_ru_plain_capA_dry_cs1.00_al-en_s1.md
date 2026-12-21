# v3_ru_s1_orig_l8_ru_plain_capA_dry_cs1.00_al-en_s1

`/home/newub/w/vamp-interface/exp_output/ace_ru_cover/audio/cover/v3_ru_s1_orig_l8_ru_plain_capA_dry_cs1.00_al-en_s1_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.771 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.342 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 42.39 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 2.33 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.5 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 3.05 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 10.79 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -2.57 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 69.02 | pass (<= 76.0) | provisional |
| room | decay_ms | 199.5 | pass (<= 400.0) | gate |
| room | decay_ms_late | 733.3 | **FAIL** (<= 400.0) | gate |
| timbre | peak_ringing_db | 12.53 | **FAIL** (<= 12.0) | gate |
| timbre | hf_hnr_db | 4.35 | pass (<= 8.0) | provisional |
| artifacts | clicks | 0 | pass (<= 3) | provisional |

**Failed:** melody_shape, reverb_late, metallic_ringing
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 1: ты входишь в зал где тишина (garbled, 0.667); 2: портрет невидим в темноте (garbled, 0.5)
Intro 10.79 s, outro 4.32 s, longest vocal gap 2.33 s.
