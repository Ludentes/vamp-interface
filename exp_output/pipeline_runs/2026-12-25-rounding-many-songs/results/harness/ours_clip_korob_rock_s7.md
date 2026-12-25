# ours_clip_korob_rock_s7

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-25-rounding-many-songs/audio/ours_clip_korob_rock_s7_00001.flac` (lang ru, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.621 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 1 | **FAIL** (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.896 | pass (>= 0.75) | gate |
| melody | notes_readable | 0.985 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 29.08 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.0 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.05 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 0.05 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 3.47 | pass (<= 15.0) | gate |
| register | f0_p90_midi | 76.06 | **FAIL** (<= 76.0) | provisional |
| room | decay_ms | 29.9 | pass (<= 400.0) | gate |
| room | decay_ms_late | 29.9 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 8.25 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 14.49 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 0 | pass (<= 3) | provisional |

**Failed:** no_skipped_line, register_p90, metallic_buzz
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: и, ситцы, парча, пожалей, зазнобушка, рожь, там, до, ночки, погожу, завижу. Of these, only written differently (check by ear): none
Lines not found or garbled: 2: есть и ситцы и парча (garbled, 0.6); 3: пожалей моя зазнобушка (garbled, 0.667); 6: там до ночки погожу (skipped, 0.25)
Intro 3.47 s, outro 5.85 s, longest vocal gap 0.0 s.
