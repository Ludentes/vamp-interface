# cov_en_k2_s7

`/home/newub/w/vamp-interface/exp_output/electro_swing/acceptance/audio/cover/cov_en_k2_s7_00001.flac` (lang en, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.797 | pass (>= 0.7) | gate |
| completeness | skipped_lines | 3 | **FAIL** (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.326 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 84.94 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 4.36 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.65 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 3.8 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 2.73 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.98 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 70.13 | pass (<= 76.0) | provisional |
| room | decay_ms | 102.3 | pass (<= 400.0) | gate |
| room | decay_ms_late | 64.9 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 7.64 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 7.44 | pass (<= 8.0) | provisional |
| artifacts | clicks | 2 | pass (<= 3) | provisional |

**Failed:** no_skipped_line, melody_shape
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 1: you step inside a quiet room (garbled, 0.667); 9: a guide walks in a tablet glows (skipped, 0.0); 11: and if the world outside goes dark (skipped, 0.0); 12: the show goes on the light still burns (skipped, 0.0)
Clicks at: 81.11, 96.88 s
Intro 2.73 s, outro 7.86 s, longest vocal gap 4.36 s.
