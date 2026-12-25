# dm_tanh_h_disco_s7

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-25-rounding-many-songs/audio/dm_tanh_h_disco_s7.flac` (lang ru, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.793 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.845 | pass (>= 0.75) | gate |
| melody | notes_readable | 1.0 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 34.04 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.0 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.2 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 1.35 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 4.27 | pass (<= 15.0) | gate |
| register | f0_p90_midi | 74.26 | pass (<= 76.0) | provisional |
| room | decay_ms | 74.8 | pass (<= 400.0) | gate |
| room | decay_ms_late | 74.8 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 6.09 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 13.64 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 0 | pass (<= 3) | provisional |

**Failed:** metallic_buzz
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: умка, умка, умка, умка, всех, умка. Of these, only written differently (check by ear): none
Lines not found or garbled: 5: умка умка свет включай (garbled, 0.5); 6: умка умка всех встречай (garbled, 0.5)
Intro 4.27 s, outro 6.89 s, longest vocal gap 0.0 s.
