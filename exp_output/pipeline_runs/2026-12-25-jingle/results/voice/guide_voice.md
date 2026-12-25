# guide_voice

`/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-25-jingle/builds/jingle_v1/audio/vocal_dry.wav` (lang ru, harness 1.5)

| Dimension | Metric | Value | Gate | Tier |
|---|---|---|---|---|
| intelligibility | word_recall | 0.615 | pass (>= 0.55) | provisional |
| completeness | skipped_lines | 0 | pass (<= 0) | content |
| completeness | repeated_lines | 0 | pass (<= 0) | content |
| melody | notes_right | 0.963 | pass (>= 0.75) | gate |
| melody | notes_readable | 1.0 | pass (>= 0.75) | provisional |
| structure | vocal_time_s | 12.05 | pass (>= 5.0) | gate |
| structure | longest_vocal_gap_s | 0.57 | pass (<= 8.0) | gate |
| structure | longest_dead_air_s | 0.5 | pass (<= 2.0) | gate |
| structure | trailing_silence_s | 0.05 | pass (<= 5.0) | provisional |
| start | first_vocal_s | 3.27 | pass (<= 15.0) | gate |
| register | f0_p90_midi | 71.06 | pass (<= 76.0) | provisional |
| room | decay_ms | 57.4 | pass (<= 400.0) | gate |
| room | decay_ms_late | 49.9 | pass (<= 400.0) | gate |
| timbre | peak_ringing_db | 9.16 | pass (<= 12.0) | gate |
| timbre | hf_hnr_db | 17.58 | **FAIL** (<= 8.0) | provisional |
| artifacts | clicks | 4 | **FAIL** (<= 3) | provisional |

**Failed:** metallic_buzz, clicks
(tiers: gate = validated; provisional = threshold from one human verdict; content = lyric-sheet fidelity, not sound quality)

Words not found: раз, экраны, витрины, три, музей. Of these, only written differently (check by ear): none
Lines not found or garbled: 1: раз экраны два витрины три сияет весь музей (garbled, 0.625)
Clicks at: 6.64, 10.26, 12.76, 14.86 s
Intro 3.27 s, outro 0.08 s, longest vocal gap 0.57 s.
