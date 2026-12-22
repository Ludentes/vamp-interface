# Spike brief: voice-only jazz with the stress-fixed lyrics (2026-12-22)

Question: is the voice-only jazz reference (A1, median recall 0.818, made with the scratch lyric copy
`exp_output/fundamentals_acceptance/lyrics/umka_jazz.ru.txt`, «Пропала́») the same when made with
`data/song_spec/lyrics/umka_jazz.ru.txt` («Пропа́ла»), which every later arm (C1, D1, D2, S1, S2: 0.65-0.72) used?
Answers: (a) still about 0.82: the band plateau is real; (b) about 0.70: the lyric change, not the band, explains most of
the gap; (c) in between; (d) could not find out.

## Arm
- V1: the spike_jazz_words A1 voice-only guide (same guide for both routes, the normal driver as used by spike_carve_bass),
  K=3, the 8 production seeds, lyrics `data/song_spec/lyrics/umka_jazz.ru.txt`. Everything else exactly as A1.
- Control: none needed beyond the per-seed comparison with A1 (same guide and seeds; only the lyric file differs). Report
  per-seed recall for A1 and V1 side by side.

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
- Time-box 45 min. ComfyUI under `systemd-run --user --scope -p MemoryMax=32G` with `--cache-none`; stop only the PID you
  started; never pkill. Port 8244.
- Archive in `exp_output/fundamentals_acceptance/spike_voice_newlyrics/`; progress.md; report.md with the per-seed table
  and the answer letter. Keep scratch scripts. Do not change `scripts/` or any original driver. Audio git-ignored.
  Commit with `git add -- <paths>` then `git commit -m ... -- <paths>` (never `git add -A`, never `git stash`), message
  ending `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`; push.
- No subagents. Return: answer letter, per-seed A1 vs V1 recall, medians (recall, Whisper, skipped, kappa, aas), commit,
  concerns.
