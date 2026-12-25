# dm_own_en_v3b_s7

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-25-demon-many-songs/audio/dm_own_en_v3b_s7.flac` (lang en, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.878 | pass (>= 0.7) | gate |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.902 | pass (>= 0.75) | gate |
| melody | notes_readable | 1.0 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 52.75 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.68 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.35 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 2.8 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 1.83 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -0.37 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 71.06 | pass (<= 76.0) | provisional |
| room | decay_ms | 104.8 | pass (<= 400.0) | gate |
| room | decay_ms_late | 69.8 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 5.93 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 11.98 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 5 | **FAIL** (<= 3) | provisional |

**Failed:** metallic_buzz, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: umka, runs, in, cases, glisten, light, come, stop, talk, rolling, umka. Of these, only written differently (check by ear): none
Lines not found or garbled: 4: come in close and stop to listen portraits talk when youre around (garbled, 0.667)
Clicks at: 0.46, 1.36, 9.81, 23.64, 34.09 s
Intro 1.83 s, outro 6.59 s, longest vocal gap 0.68 s.
