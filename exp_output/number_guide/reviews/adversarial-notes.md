# Adversarial review progress
- Read chapter, claims, findings, scripts, heads_off data. Probe p1: random control sets remove 3-6x less than the reading set. Next: melody null, first-step null, Umka attention, K docs.

## Findings saved before reboot (probes in adversarial-probes/)
- **seven-needed OVERSTATED.** p1: size removed after the output matrix, step 1, chiA_s6: read7 81.7; randA 27.7; randB 13.5 (3x and 6x less). Head counts per layer differ (read7 1/2/1/2/1 in layers 2-6; A 1/2/1/1/2; B 3/1/2/1/0), head 4.4 is in both sets, neither contains a pair sharing keys. Random arms' latent cos to base 0.974-0.997 = about jitter size (0.979-0.995): the controls hardly touched the take. Seven largest non-reading heads (5.1 5.4 3.13 6.0 6.12 6.1 5.5) = 120.6, varying part 88.2: a fair control, not run.
- Chapter table omits clicks 1 -> 6.5 (p .01), HNR 7.25 -> 7.86 (p .01), SongEval p .04; findings.md has clicks and SongEval.
- Whisper "0 words" = all 4 clips dropped by its filter in 8/8 takes (hyp empty), not a second reading. GigaAM read7: s2 "как я ... ма бейби ... тебя", s4 "ап и даун ... лав ю", s5 "бейби": chapter quotes s3 "да ба ди". "No lyric word", not "no word".
- Melody: kappa .37 vs own gate .50: base AND read7 medians fail. Score shuffles only 3; no wrong-tune control shown. No blank-lyrics arm.
- **seven-read SOFT:** its own falsifier is met in English: 1.9 .57, 4.5 .52, 6.5 .52, 2.7 .50 beat 4.3 .42 (right_word). English/blues read at step 3, jazz at step 1.
- **k-control OVERSTATED:** source doc's pre-registered rule said K=2 STAYS (RU failed clicks, EN skipped lines 5 vs 4). EN recall .950 -> .956. fundamentals-acceptance: blues recall .259/.304, jazz .069/.091, jazzvt .136/.125: words not rescued. Chapter shows only the RU song and not the verdict.
- **first-step SOFT:** p2: 0.935 reproduces; 12.7 % energy unexplained; minus mean of 3 other seeds .871; other finals to final .615-.63. Per word .88-.98 windows (lowest весь .88).
- **alarm/push ideas:** p2: Умка gets .613 mean seven-head attention, rank 49 of 64 from lowest, yet seed 6 is one where GigaAM hears it. Base takes: GigaAM hears умка in 3/8 (s3 s4 s6). Lowest: не .255, зал .284, сам .295. Need the same on a take that loses Умка.
- place-from-guide SOFT: silence in the start is a contradictory input, one step, two heads.
- Unfinished: p3 (melody with wrong notes), p4 (English recogniser), p1 percentile lines; figures not opened; half-strength only partly checked (ComfyUI: scale 1 when alpha missing, confirmed in weight_adapter/lora.py).
- p1 percentiles: randA 26th, randB 0th percentile (smallest) of 300 random draws, by varying part. While singing: read7 100.3, seven largest others 134.7.
