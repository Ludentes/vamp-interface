# auld_rock_s1

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-25-known-tunes/audio/cover/auld_rock_s1_00001.flac` (lang en, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.6 | **FAIL** (>= 0.7) | gate |
| completeness | skipped_lines | 2 | **FAIL** (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.804 | pass (>= 0.75) | gate |
| melody | notes_readable | 1.0 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 36.86 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.0 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.05 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 0.05 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 3.77 | pass (<= 15.0) | gate |
| register | f0_p90_midi | 77.12 | **FAIL** (<= 76.0) | provisional |
| room | decay_ms | 454.0 | **FAIL** (<= 400.0) | gate |
| room | decay_ms_late | 454.0 | **FAIL** (<= 400.0) | gate |
| timbre | peak_ringing_db | 13.62 | **FAIL** (<= 12.0) | gate |
| timbre | hf_hnr_db | 10.78 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 0 | pass (<= 3) | provisional |

**Failed:** intelligibility_en, no_skipped_line, register_p90, reverb_decay, reverb_late, metallic_ringing, metallic_buzz
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: auld, acquaintance, and, never, brought, to, mind, auld, acquaintance, and, auld, lang, syne, auld, auld, auld. Of these, only written differently (check by ear): none
Lines not found or garbled: 1: should auld acquaintance be forgot (garbled, 0.6); 2: and never brought to mind (skipped, 0.0); 3: should auld acquaintance be forgot (garbled, 0.6); 4: and auld lang syne (skipped, 0.0); 6: for auld lang syne (garbled, 0.5)
Intro 3.77 s, outro 7.77 s, longest vocal gap 0.0 s.
