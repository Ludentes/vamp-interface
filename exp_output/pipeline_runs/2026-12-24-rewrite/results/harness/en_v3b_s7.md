# en_v3b_s7

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-24-rewrite/audio/cover/en_v3b_s7_00001.flac` (lang en, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.9 | pass (>= 0.7) | gate |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.934 | pass (>= 0.75) | gate |
| melody | notes_readable | 0.992 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 51.11 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.93 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.4 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 4.05 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 2.08 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.02 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 71.06 | pass (<= 76.0) | provisional |
| room | decay_ms | 94.8 | pass (<= 400.0) | gate |
| room | decay_ms_late | 122.2 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 6.38 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 8.64 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 5 | **FAIL** (<= 3) | provisional |

**Failed:** metallic_buzz, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: rise, umka, sound, come, stop, portraits, rolling, guests, through. Of these, only written differently (check by ear): none
Clicks at: 0.46, 1.36, 20.44, 34.09, 52.73 s
Intro 2.08 s, outro 6.61 s, longest vocal gap 0.93 s.
