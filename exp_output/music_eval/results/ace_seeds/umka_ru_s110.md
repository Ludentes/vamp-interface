# umka_ru_s110

`/home/newub/w/vamp-interface/exp_output/ace_aas/audio/songs/umka_ru_s110_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.6 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 1 | **FAIL** (<= 0) | content |
| completeness | repeated_lines | 1 | **FAIL** (<= 0) | content |
| structure | vocal_time_s | 50.97 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 1.69 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 2.95 | **FAIL** (<= 2.0) | gate |
| structure | trailing_silence_s | 6.45 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 54.62 | **FAIL** (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -8.08 | **FAIL** (>= -4.0) | provisional |
| register | f0_p90_midi | 70.3 | pass (<= 76.0) | provisional |
| room | decay_ms | 134.7 | pass (<= 400.0) | gate |
| room | decay_ms_late | 364.2 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 11.89 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 5.65 | pass (<= 8.0) | provisional |
| artifacts | clicks | 0 | pass (<= 3) | provisional |

**Failed:** no_skipped_line, no_repeated_line, dead_air, trailing_silence, first_vocal, start_level
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 1: в темных залах музея экспонаты горят (garbled, 0.667); 2: каждый миг их сердце бьется я жив говорят (garbled, 0.625); 4: код и музыка в такт метроном не спешит (garbled, 0.625); 6: только кнопку нажми и объект оживет (skipped, 0.0)
Repeated lines: 8 at 96.63 s
Intro 54.62 s, outro 9.71 s, longest vocal gap 1.69 s.
