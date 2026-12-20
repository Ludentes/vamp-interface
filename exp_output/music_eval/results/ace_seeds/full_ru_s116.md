# full_ru_s116

`/home/newub/w/vamp-interface/exp_output/ace_aas/audio/songs/full_ru_s116_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.887 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| structure | vocal_time_s | 88.47 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 1.82 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 1.65 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 2.3 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 19.44 | **FAIL** (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -6.79 | **FAIL** (>= -4.0) | provisional |
| register | f0_p90_midi | 71.05 | pass (<= 76.0) | provisional |
| room | decay_ms | 212.0 | pass (<= 400.0) | gate |
| room | decay_ms_late | 187.1 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 10.41 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 4.4 | pass (<= 8.0) | provisional |
| artifacts | clicks | 7 | **FAIL** (<= 3) | provisional |

**Failed:** first_vocal, start_level, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Clicks at: 22.48, 23.32, 27.07, 27.59, 32.26, 32.54, 45.64 s
Intro 19.44 s, outro 5.16 s, longest vocal gap 1.82 s.
