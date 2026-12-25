# auld_pop_s1

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-25-known-tunes/audio/cover/auld_pop_s1_00001.flac` (lang en, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.9 | pass (>= 0.7) | gate |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.804 | pass (>= 0.75) | gate |
| melody | notes_readable | 1.0 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 36.87 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.0 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.1 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 0.05 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 3.76 | pass (<= 15.0) | gate |
| register | f0_p90_midi | 78.06 | **FAIL** (<= 76.0) | provisional |
| room | decay_ms | 189.6 | pass (<= 400.0) | gate |
| room | decay_ms_late | 189.6 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 13.97 | **FAIL** (<= 12.0) | gate |
| timbre | hf_hnr_db | 11.22 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 0 | pass (<= 3) | provisional |

**Failed:** register_p90, metallic_ringing, metallic_buzz
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: brought, to, mind, my. Of these, only written differently (check by ear): none
Lines not found or garbled: 2: and never brought to mind (garbled, 0.4)
Intro 3.76 s, outro 7.77 s, longest vocal gap 0.0 s.
