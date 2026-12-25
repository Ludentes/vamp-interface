# dm_tanh_h_bossa_s2

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-25-rounding-many-songs/audio/dm_tanh_h_bossa_s2.flac` (lang ru, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.793 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.828 | pass (>= 0.75) | gate |
| melody | notes_readable | 1.0 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 34.24 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.0 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.0 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 0.15 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 4.11 | pass (<= 15.0) | gate |
| register | f0_p90_midi | 74.66 | pass (<= 76.0) | provisional |
| room | decay_ms | 104.8 | pass (<= 400.0) | gate |
| room | decay_ms_late | 104.8 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 10.92 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 13.49 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 2 | pass (<= 3) | provisional |

**Failed:** metallic_buzz
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: рассказ, умка, умка, умка, умка, умка. Of these, only written differently (check by ear): рассказ
Lines not found or garbled: 5: умка умка свет включай (garbled, 0.5); 6: умка умка всех встречай (garbled, 0.5)
Clicks at: 17.92, 38.22 s
Intro 4.11 s, outro 6.85 s, longest vocal gap 0.0 s.
