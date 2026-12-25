# korob_pop_s4

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-25-known-tunes/audio/cover/korob_pop_s4_00001.flac` (lang ru, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.655 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.779 | pass (>= 0.75) | gate |
| melody | notes_readable | 1.0 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 28.88 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.0 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.15 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 0.1 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 3.62 | pass (<= 15.0) | gate |
| register | f0_p90_midi | 76.86 | **FAIL** (<= 76.0) | provisional |
| room | decay_ms | 39.9 | pass (<= 400.0) | gate |
| room | decay_ms_late | 39.9 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 11.47 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 11.17 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 1 | pass (<= 3) | provisional |

**Failed:** register_p90, metallic_buzz
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: и, ситцы, парча, зазнобушка, молодецкого, рожь, там, погожу, завижу, черноокую. Of these, only written differently (check by ear): none
Lines not found or garbled: 4: молодецкого плеча (garbled, 0.5)
Clicks at: 23.17 s
Intro 3.62 s, outro 5.9 s, longest vocal gap 0.0 s.
