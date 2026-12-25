# dm_tanh_ode_pop_s5

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-25-rounding-many-songs/audio/dm_tanh_ode_pop_s5.flac` (lang en, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.957 | pass (>= 0.7) | gate |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.762 | pass (>= 0.75) | gate |
| melody | notes_readable | 1.0 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 32.12 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.0 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 1.45 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 0.15 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 1.82 | pass (<= 15.0) | gate |
| register | f0_p90_midi | 73.66 | pass (<= 76.0) | provisional |
| room | decay_ms | 404.1 | **FAIL** (<= 400.0) | gate |
| room | decay_ms_late | 404.1 | **FAIL** (<= 400.0) | gate |
| timbre | peak_ringing_db | 10.26 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 12.38 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 0 | pass (<= 3) | provisional |

**Failed:** reverb_decay, reverb_late, metallic_buzz
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: flowers, before. Of these, only written differently (check by ear): none
Intro 1.82 s, outro 6.06 s, longest vocal gap 0.0 s.
