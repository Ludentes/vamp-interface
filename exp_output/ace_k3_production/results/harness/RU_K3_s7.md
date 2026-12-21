# RU_K3_s7

`/home/newub/w/vamp-interface/exp_output/ace_k3_production/audio/cover/RU_K3_s7_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.902 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.791 | pass (>= 0.5) | gate |
| structure | vocal_time_s | 150.18 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 1.15 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.05 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 2.0 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 4.07 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -4.64 | **FAIL** (>= -4.0) | provisional |
| register | f0_p90_midi | 66.96 | pass (<= 76.0) | provisional |
| room | decay_ms | 197.1 | pass (<= 400.0) | gate |
| room | decay_ms_late | 64.9 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 11.68 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 8.72 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 4 | **FAIL** (<= 3) | provisional |

**Failed:** start_level, metallic_buzz, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 7: умка я здесь (garbled, 0.667); 11: одно касанье поутру (garbled, 0.667)
Clicks at: 18.09, 29.95, 44.46, 95.40 s
Intro 4.07 s, outro 12.86 s, longest vocal gap 1.15 s.
