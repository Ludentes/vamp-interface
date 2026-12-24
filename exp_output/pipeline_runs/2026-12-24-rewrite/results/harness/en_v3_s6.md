# en_v3_s6

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-24-rewrite/audio/cover/en_v3_s6_00001.flac` (lang en, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.922 | pass (>= 0.7) | gate |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.869 | pass (>= 0.75) | gate |
| melody | notes_readable | 1.0 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 51.8 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.82 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.05 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 3.3 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 2.0 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -0.69 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 71.06 | pass (<= 76.0) | provisional |
| room | decay_ms | 69.8 | pass (<= 400.0) | gate |
| room | decay_ms_late | 59.9 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 6.56 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 9.89 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 6 | **FAIL** (<= 3) | provisional |

**Failed:** metallic_buzz, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: umka, in, come, close, talk, rolling, umka. Of these, only written differently (check by ear): none
Lines not found or garbled: 4: come in close and stop to listen portraits talk when youre around (garbled, 0.583)
Clicks at: 0.46, 0.72, 20.44, 34.55, 35.46, 60.46 s
Intro 2.0 s, outro 6.52 s, longest vocal gap 0.82 s.
