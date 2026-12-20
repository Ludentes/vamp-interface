# umka_ru_s111

`/home/newub/w/vamp-interface/exp_output/ace_aas/audio/songs/umka_ru_s111_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.52 | **FAIL** (>= 0.55) | provisional |
| completeness | skipped_lines | 2 | **FAIL** (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| structure | vocal_time_s | 53.73 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 3.98 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.55 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 2.2 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 16.43 | **FAIL** (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -3.71 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 70.01 | pass (<= 76.0) | provisional |
| room | decay_ms | 334.2 | pass (<= 400.0) | gate |
| room | decay_ms_late | 476.4 | **FAIL** (<= 400.0) | gate |
| timbre | peak_ringing_db | 14.6 | **FAIL** (<= 12.0) | gate |
| timbre | hf_hnr_db | 6.29 | pass (<= 8.0) | provisional |
| artifacts | clicks | 4 | **FAIL** (<= 3) | provisional |

**Failed:** intelligibility_ru, no_skipped_line, first_vocal, reverb_late, metallic_ringing, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 4: код и музыка в такт метроном не спешит (garbled, 0.625); 5: зажигай локации как елку в новый год (skipped, 0.0); 6: только кнопку нажми и объект оживет (skipped, 0.167)
Clicks at: 19.50, 20.48, 29.07, 104.56 s
Intro 16.43 s, outro 24.92 s, longest vocal gap 3.98 s.
