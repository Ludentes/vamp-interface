# dm_tanh_korob_pop_s3

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-25-rounding-many-songs/audio/dm_tanh_korob_pop_s3.flac` (lang ru, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.655 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.851 | pass (>= 0.75) | gate |
| melody | notes_readable | 0.985 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 28.93 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.0 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.3 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 0.05 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 3.48 | pass (<= 15.0) | gate |
| register | f0_p90_midi | 77.06 | **FAIL** (<= 76.0) | provisional |
| room | decay_ms | 219.5 | pass (<= 400.0) | gate |
| room | decay_ms_late | 219.5 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 9.74 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 12.09 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 1 | pass (<= 3) | provisional |

**Failed:** register_p90, metallic_buzz
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: ой, полна, и, ситцы, парча, зазнобушка, рожь, погожу, завижу, черноокую. Of these, only written differently (check by ear): none
Lines not found or garbled: 1: ой полна полна коробушка (garbled, 0.5); 2: есть и ситцы и парча (garbled, 0.6); 7: как завижу черноокую (garbled, 0.667)
Clicks at: 28.18 s
Intro 3.48 s, outro 5.99 s, longest vocal gap 0.0 s.
