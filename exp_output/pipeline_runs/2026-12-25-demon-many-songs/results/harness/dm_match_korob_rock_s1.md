# dm_match_korob_rock_s1

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-25-demon-many-songs/audio/dm_match_korob_rock_s1.flac` (lang ru, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.621 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.956 | pass (>= 0.75) | gate |
| melody | notes_readable | 1.0 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 29.06 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.0 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 1.75 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 0.1 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 3.43 | pass (<= 15.0) | gate |
| register | f0_p90_midi | 77.06 | **FAIL** (<= 76.0) | provisional |
| room | decay_ms | 199.5 | pass (<= 400.0) | gate |
| room | decay_ms_late | 199.5 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 8.92 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 15.23 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 0 | pass (<= 3) | provisional |

**Failed:** register_p90, metallic_buzz
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: полна, коробушка, и, ситцы, пожалей, зазнобушка, рожь, до, ночки, погожу, черноокую. Of these, only written differently (check by ear): none
Lines not found or garbled: 2: есть и ситцы и парча (garbled, 0.6); 6: там до ночки погожу (garbled, 0.5)
Intro 3.43 s, outro 5.91 s, longest vocal gap 0.0 s.
