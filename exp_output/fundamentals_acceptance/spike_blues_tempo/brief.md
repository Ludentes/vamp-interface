# Spike brief: the blues re-drafted faster, through the whole pipeline (2026-12-22)

Question: does the blues song, built at a faster tempo by our own pipeline (not a time-stretch), keep its words in
ACE covers? Background: `exp_output/fundamentals_acceptance/spike_blues_words/report.md`. At 60 bpm a line lasts
16 s and ACE drops lines 1–2. A 1.5× time-stretch of the guide (FAST) gave recall 0.741 with 0 skipped lines.

## Arms
- T90: a copy of `data/song_spec/drafts/fundamentals/blues_ru_a1.lead` in this folder with `bpm: 90` and nothing else
  changed. Build it through the same commands as the blues acceptance build (`exp_output/fundamentals_acceptance/blues/`
  report.md and build.txt) into this folder: score, then the guide with Awata pexp60fixvib and `--acc none` (the
  recipe's band-style guide). The blues style profile must accept 90 bpm. If it refuses, report that and stop.
- T76: the same at `bpm: 76`, to place the threshold between 60 and 90.
- Covers: K=3, 8 production seeds, on the shard (`exp_output/fundamentals_acceptance/scripts/run_cover_remote.py
  --server 192.168.87.25:8188`). Caption `blues_shuffle` (its bpm follows the guide), lyrics
  `data/song_spec/lyrics/umka_blues.ru.txt`. All seeds of an arm on the shard.
- Reference: the shard B0 baseline in `spike_blues_words` (0.509) and FAST (0.741). Compare seed-paired against B0
  (copy `spike_blues_words`' paired script).
- Score: harness v1.4 locally with the GPU visible, against each arm's own score MIDI. Also report line-level recall
  for lines 1–2 and 4–6, ACE alignment path frames per line (as spike_blues_words measured them), and mix swing.

## Pre-registered answers
(a) T90 reaches recall median ≥ 0.75 with 0 skipped: adopt 90 bpm for this blues and use line duration as the gate
input; (b) T90 ≈ FAST (0.70–0.75): tempo is the lever, but not enough alone; (c) T90 well below FAST: the time-stretch
helped by something other than tempo (for example the stretched synth voice); (d) could not find out. Also report where
T76 falls, and the seconds per line and syllables per second for each arm, so that the gate can be calibrated.

## Settings (copied from docs/guides/ace-cover-production-recipe.md, 2026-12-22)
- Register: the existing acceptance build (`--tessitura 67`, no sung note below E4; transposition +5 per
  `exp_output/fundamentals_acceptance/transpose_choice.md`).
- Swing in the guide from the score feel (`--acc texture`); measure swing of guide and covers.
- Noised start K=3 (`--noise-start 3`); 8 production seeds; rank with `exp_output/ace_ru_cover/scripts/picks.py`.
- cs 1.0; `--lyric-mode acute`; ACE time signature "4"; caption: the jazz acceptance caption in
  `exp_output/final_v3/scripts/ace_common.py`, unchanged.
- RU guide voice Awata pexp60fixvib. Lyrics: `data/song_spec/lyrics/umka_jazz.ru.txt` (stress fixed in f5dd1666) — use it
  the same way the earlier spikes used their scratch copy; note in the report if it differs from what they used.
- Scoring: harness v1.4 via `scripts/music_eval/uvrun.sh`; full songs only; score the guide too; ACE aas coverage per take.

## Rules
- Time-box 2.5 h. Generation on the shard only; the local 5090 may also be used for ACE if the shard is slower, but
  keep each arm's seeds on one box. ComfyUI locally (if used) under `systemd-run --user --scope -p MemoryMax=32G` with
  `--cache-none`, port 8244, and stop only the PID you started. Never pkill or killall. Do not restart or reconfigure
  the shard's service.
- Archive in `exp_output/fundamentals_acceptance/spike_blues_tempo/`; progress.md after each milestone; report.md. Keep
  every scratch script. Do not change `scripts/`, the original draft, drivers or lyric files. Audio is git-ignored. Commit with
  `git add -- <paths>` then `git commit -m ... -- <paths>` (never `git add -A`, never `git stash`), ending
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`; push.
- No subagents. Return: the answer letter, per-arm medians (recall, Whisper, skipped, kappa, aas, mix swing), paired
  diffs, seconds per line and syllable rate per arm, commit, files outside commits, concerns.
