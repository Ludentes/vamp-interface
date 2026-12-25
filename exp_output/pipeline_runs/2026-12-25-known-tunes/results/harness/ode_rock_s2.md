# ode_rock_s2

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-25-known-tunes/audio/cover/ode_rock_s2_00001.flac` (lang en, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.826 | pass (>= 0.7) | gate |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.885 | pass (>= 0.75) | gate |
| melody | notes_readable | 0.968 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 31.32 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.7 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.05 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 2.25 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 1.95 | pass (<= 15.0) | gate |
| register | f0_p90_midi | 74.06 | pass (<= 76.0) | provisional |
| room | decay_ms | 249.4 | pass (<= 400.0) | gate |
| room | decay_ms_late | 249.4 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 10.5 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 13.03 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 0 | pass (<= 3) | provisional |

**Failed:** metallic_buzz
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: thee, of, glory, of, love, flowers, before, melt. Of these, only written differently (check by ear): none
Lines not found or garbled: 2: god of glory lord of love (garbled, 0.5); 3: hearts unfold like flowers before thee (garbled, 0.667)
Intro 1.95 s, outro 6.03 s, longest vocal gap 0.7 s.
