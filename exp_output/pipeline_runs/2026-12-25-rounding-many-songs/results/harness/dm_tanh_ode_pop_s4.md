# dm_tanh_ode_pop_s4

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-25-rounding-many-songs/audio/dm_tanh_ode_pop_s4.flac` (lang en, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.87 | pass (>= 0.7) | gate |
| completeness | skipped_lines | 1 | **FAIL** (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.887 | pass (>= 0.75) | gate |
| melody | notes_readable | 0.984 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 32.15 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.0 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.0 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 3.1 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 1.76 | pass (<= 15.0) | gate |
| register | f0_p90_midi | 74.06 | pass (<= 76.0) | provisional |
| room | decay_ms | 424.0 | **FAIL** (<= 400.0) | gate |
| room | decay_ms_late | 424.0 | **FAIL** (<= 400.0) | gate |
| timbre | peak_ringing_db | 12.69 | **FAIL** (<= 12.0) | gate |
| timbre | hf_hnr_db | 12.75 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 0 | pass (<= 3) | provisional |

**Failed:** no_skipped_line, reverb_decay, reverb_late, metallic_ringing, metallic_buzz
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: hearts, unfold, like, flowers, before, sun. Of these, only written differently (check by ear): sun
Lines not found or garbled: 3: hearts unfold like flowers before thee (skipped, 0.333)
Intro 1.76 s, outro 6.09 s, longest vocal gap 0.0 s.
