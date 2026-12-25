# ours_clip_ode_pop_s2

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-25-rounding-many-songs/audio/ours_clip_ode_pop_s2_00001.flac` (lang en, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.804 | pass (>= 0.7) | gate |
| completeness | skipped_lines | 1 | **FAIL** (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.921 | pass (>= 0.75) | gate |
| melody | notes_readable | 1.0 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 32.11 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.0 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 1.9 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 0.1 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 1.89 | pass (<= 15.0) | gate |
| register | f0_p90_midi | 74.26 | pass (<= 76.0) | provisional |
| room | decay_ms | 284.4 | pass (<= 400.0) | gate |
| room | decay_ms_late | 284.4 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 9.45 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 15.86 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 0 | pass (<= 3) | provisional |

**Failed:** no_skipped_line, metallic_buzz
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: god, of, glory, lord, of, love, flowers, of, giver. Of these, only written differently (check by ear): none
Lines not found or garbled: 2: god of glory lord of love (skipped, 0.0)
Intro 1.89 s, outro 6.0 s, longest vocal gap 0.0 s.
