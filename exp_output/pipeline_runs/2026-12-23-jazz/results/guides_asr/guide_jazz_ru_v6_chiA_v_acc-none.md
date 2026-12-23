# guide_jazz_ru_v6_chiA_v_acc-none

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-23-jazz/guides/jazz_ru_v6_chiA_v_acc-none_full_guide.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.672 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.442 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 51.98 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.81 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.75 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 6.2 | **FAIL** (<= 5.0) | provisional |
| start | first_vocal_s | 1.84 | pass (<= 15.0) | gate |
| start | start_mix_rel_db_40 | -1.28 | pass (>= -4.0) | provisional |
| register | f0_p90_midi | 71.21 | pass (<= 76.0) | provisional |
| room | decay_ms | 49.9 | pass (<= 400.0) | gate |
| room | decay_ms_late | 77.3 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 6.27 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 14.54 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 12 | **FAIL** (<= 3) | provisional |

**Failed:** melody_shape, trailing_silence, metallic_buzz, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 5: связь оборвется бывает зал не заметит потери (garbled, 0.571); 7: бросьте пульты бросьте флешки ровно в десять ждем гостей (garbled, 0.667)
Clicks at: 2.73, 3.20, 9.12, 10.03, 12.07, 13.64, 24.49, 25.29, 30.75, 46.37, 46.84, 56.82 s
Intro 1.84 s, outro 6.25 s, longest vocal gap 0.81 s.
