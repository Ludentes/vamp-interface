# en_pop_s4

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-25-lesson-voices/audio/cover/en_pop_s4_00001.flac` (lang en, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.867 | pass (>= 0.7) | gate |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.877 | pass (>= 0.75) | gate |
| melody | notes_readable | 0.983 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 34.06 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.0 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.05 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 7.3 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 4.02 | pass (<= 15.0) | gate |
| register | f0_p90_midi | 75.86 | pass (<= 76.0) | provisional |
| room | decay_ms | 538.8 | **FAIL** (<= 400.0) | gate |
| room | decay_ms_late | 538.8 | **FAIL** (<= 400.0) | gate |
| timbre | peak_ringing_db | 7.78 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 11.82 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 2 | pass (<= 3) | provisional |

**Failed:** trailing_silence, reverb_decay, reverb_late, metallic_buzz
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: umka, umka, the, umka, umka, umka. Of these, only written differently (check by ear): none
Lines not found or garbled: 5: umka umka light the hall (garbled, 0.6); 6: umka umka greet us all (garbled, 0.6)
Clicks at: 12.84, 33.15 s
Intro 4.02 s, outro 7.12 s, longest vocal gap 0.0 s.
