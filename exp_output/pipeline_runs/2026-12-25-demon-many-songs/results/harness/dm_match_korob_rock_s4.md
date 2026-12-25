# dm_match_korob_rock_s4

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-25-demon-many-songs/audio/dm_match_korob_rock_s4.flac` (lang ru, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.724 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.941 | pass (>= 0.75) | gate |
| melody | notes_readable | 1.0 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 28.92 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.0 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.95 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 0.1 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 3.62 | pass (<= 15.0) | gate |
| register | f0_p90_midi | 77.06 | **FAIL** (<= 76.0) | provisional |
| room | decay_ms | 34.9 | pass (<= 400.0) | gate |
| room | decay_ms_late | 34.9 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 8.16 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 15.39 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 0 | pass (<= 3) | provisional |

**Failed:** register_p90, metallic_buzz
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: и, ситцы, пожалей, зазнобушка, молодецкого, рожь, погожу, черноокую. Of these, only written differently (check by ear): погожу
Lines not found or garbled: 3: пожалей моя зазнобушка (garbled, 0.667); 4: молодецкого плеча (garbled, 0.5)
Intro 3.62 s, outro 5.86 s, longest vocal gap 0.0 s.
