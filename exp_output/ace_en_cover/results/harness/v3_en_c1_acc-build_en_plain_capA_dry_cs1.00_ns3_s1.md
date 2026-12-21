# v3_en_c1_acc-build_en_plain_capA_dry_cs1.00_ns3_s1

`/home/newub/w/vamp-interface/exp_output/ace_en_cover/audio/cover/v3_en_c1_acc-build_en_plain_capA_dry_cs1.00_ns3_s1_00001.flac` (lang en, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.949 | pass (>= 0.7) | gate |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.849 | pass (>= 0.5) | gate |
| structure | vocal_time_s | 172.92 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.64 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.2 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 5.75 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 3.87 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -4.17 | **FAIL** (>= -4.0) | provisional |
| register | f0_p90_midi | 68.06 | pass (<= 76.0) | provisional |
| room | decay_ms | 99.8 | pass (<= 400.0) | gate |
| room | decay_ms_late | 124.7 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 11.83 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 9.09 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 3 | pass (<= 3) | provisional |

**Failed:** trailing_silence, start_level, metallic_buzz
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Clicks at: 19.64, 34.05, 54.02 s
Intro 3.87 s, outro 12.85 s, longest vocal gap 0.64 s.
