# korob_pop_s3

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-25-known-tunes/audio/cover/korob_pop_s3_00001.flac` (lang ru, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.552 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 2 | **FAIL** (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.794 | pass (>= 0.75) | gate |
| melody | notes_readable | 1.0 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 29.0 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.0 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.25 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 0.05 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 3.47 | pass (<= 15.0) | gate |
| register | f0_p90_midi | 77.06 | **FAIL** (<= 76.0) | provisional |
| room | decay_ms | 234.5 | pass (<= 400.0) | gate |
| room | decay_ms_late | 234.5 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 9.07 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 11.18 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 0 | pass (<= 3) | provisional |

**Failed:** no_skipped_line, register_p90, metallic_buzz
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: коробушка, и, ситцы, парча, пожалей, моя, зазнобушка, молодецкого, рожь, погожу, как, завижу, черноокую. Of these, only written differently (check by ear): none
Lines not found or garbled: 3: пожалей моя зазнобушка (skipped, 0.0); 7: как завижу черноокую (skipped, 0.0)
Intro 3.47 s, outro 5.93 s, longest vocal gap 0.0 s.
