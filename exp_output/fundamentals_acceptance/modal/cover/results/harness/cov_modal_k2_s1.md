# cov_modal_k2_s1

`/home/newub/w/vamp-interface/exp_output/fundamentals_acceptance/audio/cover/cov_modal_k2_s1_00001.flac` (lang ru, harness 1.4)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.763 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 1 | **FAIL** (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | dtw_kappa | 0.32 | **FAIL** (>= 0.5) | gate |
| structure | vocal_time_s | 39.04 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.57 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.35 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 3.0 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 2.35 | pass (<= 15.0) | gate |
| register | f0_p90_midi | 68.08 | pass (<= 76.0) | provisional |
| room | decay_ms | 64.9 | pass (<= 400.0) | gate |
| room | decay_ms_late | 97.3 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 7.98 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 4.79 | pass (<= 8.0) | provisional |
| artifacts | clicks | 2 | pass (<= 3) | provisional |

**Failed:** no_skipped_line, melody_shape
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Lines not found or garbled: 4: умка свет тепло и звук (skipped, 0.2); 6: гость стоит рассказ идет (garbled, 0.5); 8: умка свет тепло и звук (garbled, 0.4)
Clicks at: 1.25, 5.59 s
Intro 2.35 s, outro 6.96 s, longest vocal gap 0.57 s.
