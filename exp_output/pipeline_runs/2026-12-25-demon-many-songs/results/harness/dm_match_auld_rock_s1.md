# dm_match_auld_rock_s1

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-25-demon-many-songs/audio/dm_match_auld_rock_s1.flac` (lang en, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.55 | **FAIL** (>= 0.7) | gate |
| completeness | skipped_lines | 3 | **FAIL** (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.946 | pass (>= 0.75) | gate |
| melody | notes_readable | 1.0 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 36.87 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.0 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.15 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 0.05 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 3.77 | pass (<= 15.0) | gate |
| register | f0_p90_midi | 77.86 | **FAIL** (<= 76.0) | provisional |
| room | decay_ms | 179.6 | pass (<= 400.0) | gate |
| room | decay_ms_late | 179.6 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 11.61 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 17.14 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 0 | pass (<= 3) | provisional |

**Failed:** intelligibility_en, no_skipped_line, register_p90, metallic_buzz
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: auld, forgot, and, auld, forgot, and, auld, lang, syne, auld, lang, syne, auld, lang, syne, auld, lang, syne. Of these, only written differently (check by ear): forgot, forgot
Lines not found or garbled: 4: and auld lang syne (skipped, 0.0); 5: for auld lang syne my dear (garbled, 0.5); 6: for auld lang syne (skipped, 0.25); 8: for auld lang syne (skipped, 0.25)
Intro 3.77 s, outro 7.76 s, longest vocal gap 0.0 s.
