# voice_en_v3

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-23-jazz-en/builds/jazz_en_v3/audio/vocal_dry.wav` (lang en, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.7 | pass (>= 0.7) | gate |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| structure | vocal_time_s | 52.3 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.75 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.75 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 0.05 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 3.65 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.43 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 71.06 | pass (<= 76.0) | provisional |
| room | decay_ms | 64.9 | pass (<= 400.0) | gate |
| room | decay_ms_late | 44.9 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 7.68 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 16.93 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 9 | **FAIL** (<= 3) | provisional |

**Failed:** metallic_buzz, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: museum, museum, how, umka, runs, walks, cases, glisten, does, sound, stop, portraits, internets, out, keep, on, strolling, videos, on, with, within, swing, lights, screens, lit, by, umka. Of these, only written differently (check by ear): none
Lines not found or garbled: 1: rise museum shine museum watch how umka runs the show (garbled, 0.4); 3: in walks someone cases glisten light comes up and so does sound (garbled, 0.583); 6: videos keep right on rolling each with a story within it (garbled, 0.636)
Clicks at: 8.63, 10.94, 23.21, 25.49, 25.72, 47.30, 50.90, 52.75, 58.65 s
Intro 3.65 s, outro 0.08 s, longest vocal gap 0.75 s.
