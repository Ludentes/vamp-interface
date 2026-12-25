# ode_rock_s7

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-25-known-tunes/audio/cover/ode_rock_s7_00001.flac` (lang en, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.913 | pass (>= 0.7) | gate |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.852 | pass (>= 0.75) | gate |
| melody | notes_readable | 0.968 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 31.33 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.63 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 2.05 | **FAIL** (<= 2.0) | gate |
| structure | trailing_silence_s | 0.1 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 1.78 | pass (<= 15.0) | gate |
| register | f0_p90_midi | 74.06 | pass (<= 76.0) | provisional |
| room | decay_ms | 114.7 | pass (<= 400.0) | gate |
| room | decay_ms_late | 144.7 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 10.53 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 11.34 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 0 | pass (<= 3) | provisional |

**Failed:** dead_air, metallic_buzz
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: of, love, flowers, before. Of these, only written differently (check by ear): none
Lines not found or garbled: 2: god of glory lord of love (garbled, 0.667)
Intro 1.78 s, outro 6.26 s, longest vocal gap 0.63 s.
