# dm_match_auld_rock_s7

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-25-demon-many-songs/audio/dm_match_auld_rock_s7.flac` (lang en, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.625 | **FAIL** (>= 0.7) | gate |
| completeness | skipped_lines | 3 | **FAIL** (<= 0) | content |
| completeness | repeated_lines | 1 | **FAIL** (<= 0) | content |
| melody | notes_right | 0.929 | pass (>= 0.75) | gate |
| melody | notes_readable | 1.0 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 36.9 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.0 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.0 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 0.05 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 3.76 | pass (<= 15.0) | gate |
| register | f0_p90_midi | 77.86 | **FAIL** (<= 76.0) | provisional |
| room | decay_ms | 219.5 | pass (<= 400.0) | gate |
| room | decay_ms_late | 219.5 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 10.58 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 18.25 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 0 | pass (<= 3) | provisional |

**Failed:** intelligibility_en, no_skipped_line, no_repeated_line, register_p90, metallic_buzz
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: auld, auld, auld, lang, syne, auld, lang, syne, auld, lang, syne, well, auld, lang, syne. Of these, only written differently (check by ear): none
Lines not found or garbled: 4: and auld lang syne (skipped, 0.25); 5: for auld lang syne my dear (garbled, 0.5); 6: for auld lang syne (skipped, 0.25); 8: for auld lang syne (skipped, 0.25)
Repeated lines: 2 at 17.95 s
Intro 3.76 s, outro 7.74 s, longest vocal gap 0.0 s.
