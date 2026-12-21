# EN_K2_s5

`/home/newub/w/vamp-interface/exp_output/ace_k3_production/audio/cover/EN_K2_s5_00001.flac` (lang en, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.939 | pass (>= 0.7) | gate |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.706 | pass (>= 0.5) | gate |
| structure | vocal_time_s | 150.04 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.82 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.15 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 3.2 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 4.05 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -4.0 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 67.09 | pass (<= 76.0) | provisional |
| room | decay_ms | 117.2 | pass (<= 400.0) | gate |
| room | decay_ms_late | 89.8 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 11.53 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 8.71 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 0 | pass (<= 3) | provisional |

**Failed:** metallic_buzz
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 5: umka im here (garbled, 0.667); 7: umka im here (garbled, 0.667)
Intro 4.05 s, outro 12.87 s, longest vocal gap 0.82 s.
