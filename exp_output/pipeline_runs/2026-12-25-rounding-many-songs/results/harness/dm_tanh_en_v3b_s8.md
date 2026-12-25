# dm_tanh_en_v3b_s8

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-25-rounding-many-songs/audio/dm_tanh_en_v3b_s8.flac` (lang en, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.911 | pass (>= 0.7) | gate |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.844 | pass (>= 0.75) | gate |
| melody | notes_readable | 1.0 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 51.71 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.82 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.15 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 2.9 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 1.86 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.11 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 71.06 | pass (<= 76.0) | provisional |
| room | decay_ms | 102.3 | pass (<= 400.0) | gate |
| room | decay_ms_late | 89.8 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 7.93 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 9.92 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 7 | **FAIL** (<= 3) | provisional |

**Failed:** metallic_buzz, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: umka, in, walks, portraits, talk, rolling, screens, umka. Of these, only written differently (check by ear): none
Clicks at: 0.46, 1.36, 23.64, 30.45, 34.09, 57.04, 60.45 s
Intro 1.86 s, outro 6.63 s, longest vocal gap 0.82 s.
