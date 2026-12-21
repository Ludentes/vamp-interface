# v3_en_c1_acc-build_en_plain_capA_dry_cs1.00_ns3_s2

`/home/newub/w/vamp-interface/exp_output/ace_en_cover/audio/cover/v3_en_c1_acc-build_en_plain_capA_dry_cs1.00_ns3_s2_00001.flac` (lang en, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.93 | pass (>= 0.7) | gate |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.872 | pass (>= 0.5) | gate |
| structure | vocal_time_s | 173.57 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.79 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.0 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 5.75 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 3.84 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -3.65 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 68.67 | pass (<= 76.0) | provisional |
| room | decay_ms | 89.8 | pass (<= 400.0) | gate |
| room | decay_ms_late | 99.8 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 13.61 | **FAIL** (<= 12.0) | gate |
| timbre | hf_hnr_db | 9.94 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 1 | pass (<= 3) | provisional |

**Failed:** trailing_silence, metallic_ringing, metallic_buzz
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Clicks at: 137.09 s
Intro 3.84 s, outro 12.88 s, longest vocal gap 0.79 s.
