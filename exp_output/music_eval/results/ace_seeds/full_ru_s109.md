# full_ru_s109

`/home/newub/w/vamp-interface/exp_output/ace_aas/audio/songs/full_ru_s109_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.8 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| structure | vocal_time_s | 81.0 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 1.64 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.35 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 2.7 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 16.63 | **FAIL** (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -4.05 | **FAIL** (>= -4.0) | provisional |
| register | f0_p90_midi | 71.02 | pass (<= 76.0) | provisional |
| room | decay_ms | 154.6 | pass (<= 400.0) | gate |
| room | decay_ms_late | 349.2 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 8.88 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 3.98 | pass (<= 8.0) | provisional |
| artifacts | clicks | 5 | **FAIL** (<= 3) | provisional |

**Failed:** first_vocal, start_level, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 2: каждый миг их сердце бьется я жив говорят (garbled, 0.375)
Clicks at: 24.75, 33.74, 87.16, 93.53, 103.63 s
Intro 16.63 s, outro 15.03 s, longest vocal gap 1.64 s.
