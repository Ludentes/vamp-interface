# ours_clip_auld_rock_s2

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-25-rounding-many-songs/audio/ours_clip_auld_rock_s2_00001.flac` (lang en, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.85 | pass (>= 0.7) | gate |
| completeness | skipped_lines | 1 | **FAIL** (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.945 | pass (>= 0.75) | gate |
| melody | notes_readable | 0.982 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 36.86 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.0 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.05 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 1.7 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 3.75 | pass (<= 15.0) | gate |
| register | f0_p90_midi | 77.86 | **FAIL** (<= 76.0) | provisional |
| room | decay_ms | 199.5 | pass (<= 400.0) | gate |
| room | decay_ms_late | 199.5 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 10.56 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 15.63 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 0 | pass (<= 3) | provisional |

**Failed:** no_skipped_line, register_p90, metallic_buzz
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: auld, auld, auld, lang, syne, take. Of these, only written differently (check by ear): none
Lines not found or garbled: 4: and auld lang syne (skipped, 0.25)
Intro 3.75 s, outro 7.79 s, longest vocal gap 0.0 s.
