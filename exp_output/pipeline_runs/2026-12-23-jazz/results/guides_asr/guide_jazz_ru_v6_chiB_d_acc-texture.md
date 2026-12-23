# guide_jazz_ru_v6_chiB_d_acc-texture

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-23-jazz/guides/jazz_ru_v6_chiB_d_acc-texture_full_guide.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.716 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.41 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 51.95 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.81 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.0 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 2.9 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 1.84 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.26 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 71.21 | pass (<= 76.0) | provisional |
| room | decay_ms | 62.4 | pass (<= 400.0) | gate |
| room | decay_ms_late | 67.3 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 6.27 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 11.26 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 8 | **FAIL** (<= 3) | provisional |

**Failed:** melody_shape, metallic_buzz, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 4: гость подходит ждать не надо сам начнет рассказ портрет (garbled, 0.667); 7: бросьте пульты бросьте флешки ровно в десять ждем гостей (garbled, 0.444)
Clicks at: 34.08, 36.18, 45.27, 45.91, 61.35, 61.82, 62.12, 62.26 s
Intro 1.84 s, outro 6.25 s, longest vocal gap 0.81 s.
