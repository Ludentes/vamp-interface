# voice_en_v3b

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-23-jazz-en/builds/jazz_en_v3b/audio/vocal_dry.wav` (lang en, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.7 | pass (>= 0.7) | gate |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| structure | vocal_time_s | 52.18 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.72 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.7 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 0.05 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 3.65 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.34 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 71.06 | pass (<= 76.0) | provisional |
| room | decay_ms | 74.8 | pass (<= 400.0) | gate |
| room | decay_ms_late | 74.8 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 7.44 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 16.89 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 7 | **FAIL** (<= 3) | provisional |

**Failed:** metallic_buzz, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: rise, museum, shine, museum, umka, remotes, room, walks, cases, glisten, come, stop, portraits, talk, out, on, strolling, videos, right, on, museum, museum, doors, guests, screens, umka, wakes. Of these, only written differently (check by ear): none
Lines not found or garbled: 7: rise museum shine museum doors swing open guests come through (garbled, 0.4)
Clicks at: 8.63, 19.81, 25.73, 34.08, 47.30, 52.28, 55.91 s
Intro 3.65 s, outro 0.08 s, longest vocal gap 0.72 s.
