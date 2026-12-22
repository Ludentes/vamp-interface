# Spike brief: carved band guide on jazz (2026-12-22)

Question: does a band guide carved under the voice (commit 55f26a40, `scripts/music_symbolic/guide.py` carve + gate)
keep the jazz words AND the cover's swing?
Background: `exp_output/fundamentals_acceptance/spike_jazz_words/report.md` and `.../spike_thin_band/report.md` (read
both; reuse their scripts: run_cover_spike.py, run_arms.sh, aggregate.py, the score-guided vocal swing measure and the
separator setup in spike_thin_band). Finding being tested: the jazz kit sat 17 dB over the voice at 3-8 kHz; carved it
is +14.7 dB (`docs/research/2026-12-22-ace-cover-input-math.md`, *Preventing overlaps in future guides*).

## Arms (jazz draft, K=3, the 8 production seeds)
- C1: carved band guide: `scripts/music_symbolic/guide.py <jazz build> <name> <out> --acc texture` (carving is the new
  default; the gate must pass; record the JSON "clearance" block). Jazz build:
  `exp_output/fundamentals_acceptance/jazz/cover/builds/jazz_ru_a1_tr5_pexp60fixvib`. Make the `_full` guide the same
  way the earlier spikes did (make_guides.py orig).
- Reference numbers (do not re-run): baseline band 0.091, vocal-only A1 0.818, band -12 dB B3 0.637 (spike_thin_band).

## Pre-registered answers
Words kept = K=3 median recall >= 0.70 and median skipped lines 0. Swing kept = cover mix swing probe >= 1.30 (baseline
1.45, vocal-only 1.08), and vocal swing (separated, score-guided) reported.
(a) words and swing kept; (b) words kept, swing not; (c) words improve over B3 (0.637) but < 0.70; (d) no better than B3;
(e) could not find out.

## Control
Re-make spike_thin_band B3 seed 2 (or A1 seed 2) and confirm recall within 0.03 before C1.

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
- Time-box 1.5 h. ComfyUI under `systemd-run --user --scope -p MemoryMax=32G` with `--cache-none`; stop only the PID you
  started; never pkill.
- Archive: everything in `exp_output/fundamentals_acceptance/spike_carve/`; progress.md after each milestone; report.md
  with the per-take table and the answer letter. Keep every scratch script.
- Do not change anything under `scripts/` (if the guide builder misbehaves, report it, don't patch it). Audio is
  git-ignored. Commit scripts/JSON/report with `git add -- <paths>` then `git commit -m ... -- <paths>` (shared index;
  never `git add -A`, never `git stash`), message ending `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`; push.
- No subagents. Return: answer letter, medians (recall, skipped, kappa, aas, mix swing, vocal swing), commit, files
  outside commits, concerns.
