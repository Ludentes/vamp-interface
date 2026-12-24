# en_v3_s7

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-24-rewrite/audio/cover/en_v3_s7_00001.flac` (lang en, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.878 | pass (>= 0.7) | gate |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.877 | pass (>= 0.75) | gate |
| melody | notes_readable | 1.0 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 52.24 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.74 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.25 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 4.9 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 1.84 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.26 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 71.06 | pass (<= 76.0) | provisional |
| room | decay_ms | 84.8 | pass (<= 400.0) | gate |
| room | decay_ms_late | 82.3 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 8.19 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 8.39 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 5 | **FAIL** (<= 3) | provisional |

**Failed:** metallic_buzz, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: umka, so, does, portraits, internets, out, keep, on, lit, by, umka. Of these, only written differently (check by ear): none
Lines not found or garbled: 5: internets out keep on strolling nobody misses a minute (garbled, 0.667)
Clicks at: 1.36, 23.64, 30.72, 34.09, 52.73 s
Intro 1.84 s, outro 6.56 s, longest vocal gap 0.74 s.
