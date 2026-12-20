# umka_ru_s105

`/home/newub/w/vamp-interface/exp_output/ace_aas/audio/songs/umka_ru_s105_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.64 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| structure | vocal_time_s | 42.68 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 3.91 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.55 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 2.1 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 20.68 | **FAIL** (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -4.74 | **FAIL** (>= -4.0) | provisional |
| register | f0_p90_midi | 70.81 | pass (<= 76.0) | provisional |
| room | decay_ms | 164.6 | pass (<= 400.0) | gate |
| room | decay_ms_late | 259.4 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 12.96 | **FAIL** (<= 12.0) | gate |
| timbre | hf_hnr_db | 3.59 | pass (<= 8.0) | provisional |
| artifacts | clicks | 3 | pass (<= 3) | provisional |

**Failed:** first_vocal, start_level, metallic_ringing
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 6: только кнопку нажми и объект оживет (garbled, 0.667); 7: спите алерты бот отдохни (garbled, 0.5)
Clicks at: 24.10, 25.16, 69.73 s
Intro 20.68 s, outro 34.76 s, longest vocal gap 3.91 s.
