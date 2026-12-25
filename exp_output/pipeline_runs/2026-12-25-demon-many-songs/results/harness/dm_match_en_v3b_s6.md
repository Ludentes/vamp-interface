# dm_match_en_v3b_s6

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-25-demon-many-songs/audio/dm_match_en_v3b_s6.flac` (lang en, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.889 | pass (>= 0.7) | gate |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.884 | pass (>= 0.75) | gate |
| melody | notes_readable | 0.992 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 51.23 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.9 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.05 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 3.25 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 2.06 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -0.56 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 71.06 | pass (<= 76.0) | provisional |
| room | decay_ms | 44.9 | pass (<= 400.0) | gate |
| room | decay_ms_late | 67.3 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 7.5 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 12.25 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 5 | **FAIL** (<= 3) | provisional |

**Failed:** metallic_buzz, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: umka, and, come, talk, internets, out, rolling, screens, umka, wakes. Of these, only written differently (check by ear): none
Lines not found or garbled: 4: come in close and stop to listen portraits talk when youre around (garbled, 0.667)
Clicks at: 0.46, 20.44, 21.36, 32.25, 60.46 s
Intro 2.06 s, outro 6.59 s, longest vocal gap 0.9 s.
