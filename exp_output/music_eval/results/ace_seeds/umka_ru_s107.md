# umka_ru_s107

`/home/newub/w/vamp-interface/exp_output/ace_aas/audio/songs/umka_ru_s107_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.8 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| structure | vocal_time_s | 78.19 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 5.66 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 1.95 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 2.3 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 22.24 | **FAIL** (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -4.9 | **FAIL** (>= -4.0) | provisional |
| register | f0_p90_midi | 71.07 | pass (<= 76.0) | provisional |
| room | decay_ms | 159.6 | pass (<= 400.0) | gate |
| room | decay_ms_late | 264.4 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 7.31 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 7.51 | pass (<= 8.0) | provisional |
| artifacts | clicks | 3 | pass (<= 3) | provisional |

**Failed:** first_vocal, start_level
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Clicks at: 30.15, 59.63, 59.69 s
Intro 22.24 s, outro 3.15 s, longest vocal gap 5.66 s.
