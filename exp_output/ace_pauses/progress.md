# ACE-Step umka pauses: progress log

Append-only. 2026-12-20/21 local.

- Archive set up. ComfyUI started as transient user unit `ace-pauses-comfy` (systemd-run --user, MemoryMax=32G, --cache-none, port 8199, output dir exp_output/ace_pauses/audio).
- `exp_output/ace_aas/scripts/run_generation.py` gained `--seconds N|auto`, `--lyrics-file`, `--out`, `--suffix` and `duration_rule()`; defaults unchanged (checked: the default workflow for umka_en_s115 equals the archived JSON).
- Coordinator change: no named people; all new renders use `data/song_spec/lyrics/umka.v2.{en,ru}.txt`.
- Scorer `scripts/score.py`: mix silence gaps (librosa split top_db 35), vocal gaps from Whisper word timestamps (no local separator), windowed Whisper recall (same method as intelligibility_baseline.py), AAS fields.
- A-priori duration: 8 lines x 2 bars x 4 beats x 60/66 = 58.2 s + 8 s intro + 6 s outro = 72 s. Sweep 60/66/72/80/90/120 s x 8 seeds x EN/RU started (`scripts/sweep.sh`).
- Reference scored (GPU faster-whisper float16; "Thank you." added as a hallucination marker: Whisper emits it on instrumental windows). EN ref: first sung word at 38.8 s, a 26.6 s vocal gap (66-92 s) between verse and chorus, silences 8.8-18.1 and 70.5-85.6 s. RU ref: first word at 44 s, 16 s vocal tail.
- Sweep round 1 (96 renders) scored: `results/by_duration.md`, `results/songs.csv`. 120 s with v2 lyrics: 0/16 pass the gap gate; <= 90 s: mix silences all but gone (median longest silence 0.7-1.7 s vs 15 s). Short durations (60-66 s) drop lines (AAS coverage < 0.5). 80 s is the EN sweet spot (0 dropped lines, median dit 0.151); RU is best at 90 s on dit/coverage but its intro stays long. Gate passers are few per cell (1-5 of 8).
- Round 2 started (`scripts/sweep2.sh`): seeds 109-116 at 80 and 90 s, plus a no-[chorus]-tag lyric variant at 80 s.
- Round 2 scored. No-[chorus]-tag variant hurts (EN 23 lines under 0.5 coverage in 8 renders). Whisper drops 5-10 windows per RU song (subtitle hallucinations), so Whisper-word intro/gap numbers are unreliable for RU.
- Added `scripts/vocal_activity.py`: Demucs htdemucs vocal stem (GPU, uv env `uvrun_sep.sh`, 22 min first install of torch), RMS activity within 30 dB of the stem's p99. On the references it agrees with Whisper for EN (intro 39.8 vs 38.8 s, gap 25.7 vs 26.6 s). Gate v2 uses the stem numbers. With it, 72 s (the a-priori rule) has the best pass rate (EN 4/8, RU 6/8) with few dropped lines (EN 3, RU 9 of 64).
- Coordinator: measurement-first order; picks provisional; no copy into finals/ until `exp_output/music_eval/report.md` with gates exists.
- Round 3: seeds 109-116 at `--seconds auto` (72 s) for best-of-16 at the rule.
- Round 3 scored (160 renders total). Provisional picks at the rule (72 s, best of 16): EN umka_en_v2_d72_s102 (dit 0.183, recall 0.899, first vocal 13.5 s, no internal silence); RU umka_ru_v2_d72_s101 (dit 0.143, cov min 0.63, recall 0.62) and off-rule alternative umka_ru_v2_d66_s105 (dit 0.177). Copied to `audio/picks/`. NOT copied into finals/: `exp_output/music_eval/report.md` with gates does not exist yet (coordinator's order). ComfyUI unit `ace-pauses-comfy` stopped. report.md written.
