# twin_en_k3_s4

`/home/newub/w/vamp-interface/exp_output/electro_swing/acceptance/audio/cover/twin_en_k3_s4_00001.flac` (lang en, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.899 | pass (>= 0.7) | gate |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.462 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 94.2 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.0 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.65 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 3.75 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 2.21 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.36 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 69.97 | pass (<= 76.0) | provisional |
| room | decay_ms | 99.8 | pass (<= 400.0) | gate |
| room | decay_ms_late | 99.8 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 6.76 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 8.69 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 6 | **FAIL** (<= 3) | provisional |

**Failed:** melody_shape, metallic_buzz, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 6: every hall the whole day through (garbled, 0.5); 22: every hall the whole day through (garbled, 0.5)
Clicks at: 1.96, 13.76, 37.37, 97.37, 98.35, 99.34 s
Intro 2.21 s, outro 7.87 s, longest vocal gap 0.0 s.
