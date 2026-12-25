# dm_tanh_v1_s1

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-25-rounding-many-songs/audio/dm_tanh_v1_s1.flac` (lang ru, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.615 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.852 | pass (>= 0.75) | gate |
| melody | notes_readable | 1.0 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 11.81 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.57 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 1.25 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 5.75 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 1.65 | pass (<= 15.0) | gate |
| register | f0_p90_midi | 70.86 | pass (<= 76.0) | provisional |
| room | decay_ms | 239.5 | pass (<= 400.0) | gate |
| room | decay_ms_late | 264.4 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 7.37 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 7.71 | pass (<= 8.0) | provisional |
| artifacts | clicks | 6 | **FAIL** (<= 3) | provisional |

**Failed:** trailing_silence, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: весь, музей, парадом, умка, умка. Of these, only written differently (check by ear): none
Lines not found or garbled: 2: кто командует парадом умка умка (garbled, 0.6)
Clicks at: 7.88, 8.49, 8.99, 12.29, 12.90, 13.98 s
Intro 1.65 s, outro 5.87 s, longest vocal gap 0.57 s.
