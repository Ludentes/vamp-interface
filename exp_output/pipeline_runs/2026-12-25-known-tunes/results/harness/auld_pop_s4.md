# auld_pop_s4

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-25-known-tunes/audio/cover/auld_pop_s4_00001.flac` (lang en, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.825 | pass (>= 0.7) | gate |
| completeness | skipped_lines | 1 | **FAIL** (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.911 | pass (>= 0.75) | gate |
| melody | notes_readable | 1.0 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 35.1 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 1.12 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.85 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 0.05 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 3.78 | pass (<= 15.0) | gate |
| register | f0_p90_midi | 78.06 | **FAIL** (<= 76.0) | provisional |
| room | decay_ms | 468.9 | **FAIL** (<= 400.0) | gate |
| room | decay_ms_late | 823.1 | **FAIL** (<= 400.0) | gate |
| timbre | peak_ringing_db | 13.75 | **FAIL** (<= 12.0) | gate |
| timbre | hf_hnr_db | 12.05 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 0 | pass (<= 3) | provisional |

**Failed:** no_skipped_line, register_p90, reverb_decay, reverb_late, metallic_ringing, metallic_buzz
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: auld, and, auld, auld, lang, syne, yet. Of these, only written differently (check by ear): none
Lines not found or garbled: 4: and auld lang syne (skipped, 0.25)
Intro 3.78 s, outro 8.4 s, longest vocal gap 1.12 s.
