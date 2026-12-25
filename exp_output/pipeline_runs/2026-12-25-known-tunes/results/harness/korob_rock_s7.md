# korob_rock_s7

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-25-known-tunes/audio/cover/korob_rock_s7_00001.flac` (lang ru, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.69 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.894 | pass (>= 0.75) | gate |
| melody | notes_readable | 0.971 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 29.02 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.0 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.15 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 0.25 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 3.5 | pass (<= 15.0) | gate |
| register | f0_p90_midi | 76.86 | **FAIL** (<= 76.0) | provisional |
| room | decay_ms | 74.8 | pass (<= 400.0) | gate |
| room | decay_ms_late | 74.8 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 9.13 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 10.35 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 1 | pass (<= 3) | provisional |

**Failed:** register_p90, metallic_buzz
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: и, ситцы, парча, пожалей, зазнобушка, в, рожь, погожу, черноокую. Of these, only written differently (check by ear): и, погожу
Lines not found or garbled: 3: пожалей моя зазнобушка (garbled, 0.667)
Clicks at: 21.80 s
Intro 3.5 s, outro 5.88 s, longest vocal gap 0.0 s.
