# Spike brief: thin band, vocal swing, blues vocal-only (2026-12-22)

Kirill asked for more data after the jazz spike (`exp_output/fundamentals_acceptance/spike_jazz_words/report.md`, read it
first, then reuse its scripts: `scripts/run_cover_spike.py`, `run_arms.sh`, `aggregate.py`, `spike_build.py`, `guides.sh`).
That spike found: the band in the jazz guide makes ACE drop the Russian words (K=3 median recall 0.09 with band, 0.82
vocal-only), but the vocal-only covers lose swing (cover swing probe 1.45 -> ~1.08; probe unreliable on vocal-only).

## Questions (one per part; each part reports separately)

Part 1 — which band element costs the words, and can a thinner band keep both words and swing? Jazz draft, K=3, seeds 1-8:
- B1: bass + kit (the texture's piano stem rendered from the bass notes only, no comping/right hand), kit as `--acc texture`.
- B2: kit only (no piano stem at all).
- B3: the full `--acc texture` band, 12 dB quieter than now relative to the vocal (same parts, level only).
Build these with scratch wrappers in this folder (like `spike_build.py`); do NOT change anything under `scripts/`.
Words kept = K=3 median recall >= 0.70 and median skipped lines 0. Swing kept = cover swing >= 1.30 (baseline 1.45) by the
probe the jazz spike used, AND by the Part 2 vocal measure.

Part 2 — does the singing itself still swing in vocal-only covers? Find the repo's vocal separator (look for the stems
work under `exp_output/ace_pauses/` and earlier docs) and a swing measure that works on a separated vocal (e.g. onsets of
aligned syllables on swung eighth pairs, long/short ratio). Measure: the jazz spike's baseline, A1 (vocal-only), A3
(vocal-only straight) covers, and Part 1's arms.
CONTROL (must pass before any Part 2 number counts): the measure, run on the guides' own dry vocals, must read the swung
jazz guide clearly above the straight guide (`guides_straight/`), e.g. >= 1.3 vs <= 1.1. If it cannot separate them, the
Part 2 answer is "could not find out" — say so, do not tune until it agrees.

Part 3 — does vocal-only fix the blues too? Blues draft (`data/song_spec/drafts/fundamentals/blues_ru_a1.*`, use the
corrected scratch lyrics `exp_output/fundamentals_acceptance/lyrics/` with «фл+еш-кой`; do NOT edit the approved lyric files),
`--acc none`, K=3, seeds 1-8; also run the best Part 1 arm on blues if one passes words-kept on jazz. Baseline blues K=3
median recall 0.30 (`exp_output/fundamentals_acceptance/cell_table.md`). Also re-score the blues guide and covers with the
repeated AAB lines merged (count a repeated line once) to separate ASR confusion from real losses.

## Enumerated answers (write which applies per part, before you look at the aggregate)
Part 1: (a) bass+kit keeps words and swing; (b) kit-only keeps both; (c) quieter full band keeps both; (d) some arm keeps
words but none keeps swing — words-vs-band trade-off stands; (e) no arm keeps words; (f) could not find out.
Part 2: (a) vocal-only covers still swing in the vocal (>= 1.3) — the probe drop was the band, not the singing; (b) the
vocal goes straight (<= 1.1); (c) in between; (d) could not find out (control failed).
Part 3: (a) blues vocal-only reaches words-kept; (b) improves but < 0.70; (c) no change; the merged-line re-score says
how much of the loss is measurement; (d) could not find out.

## Settings (copied from docs/guides/ace-cover-production-recipe.md, 2026-12-22 — use exactly these)
- Register: built with `--tessitura 67`, no sung note below E4 (use the existing acceptance builds/transpositions in
  `exp_output/fundamentals_acceptance/transpose_choice.md`).
- Swing: in the guide from the score feel (`--acc texture` is the band version); measure swing of guide and covers.
- Noised start: K=3 (`--noise-start 3`) for all arms here (spike rule, matches the jazz spike).
- Seeds: the 8 production seeds; rank with `exp_output/ace_ru_cover/scripts/picks.py`.
- Cover strength cs 1.0; `--lyric-mode acute`; ACE time signature "4".
- Caption: the acceptance captions in `exp_output/final_v3/scripts/ace_common.py` (jazz/blues), unchanged.
- RU guide voice: Awata pexp60fixvib.
- Scoring: harness `scripts/music_eval/` v1.4 via `scripts/music_eval/uvrun.sh`; full songs only. Score each guide too.

## Control for the GPU arms
Re-make one jazz spike take (A1 seed 2) and confirm it reproduces (recall within 0.03) before running new arms.

## Rules
- Time-box 2.5 h wall-clock total; if hit, stop, write what you have, answer "could not find out" for unfinished parts.
- ComfyUI: start it yourself under `systemd-run --user --scope -p MemoryMax=32G` with `--cache-none`; stop only the process
  you started, by its PID, when done. Never pkill.
- Durable archive: everything in `exp_output/fundamentals_acceptance/spike_thin_band/`. Append to `progress.md` there
  after each milestone. Write the full report to `report.md` there (tables per arm: guide recall/skipped, cover recall
  median+range, skipped, kappa, aas coverage, cover swing probe, vocal swing). Keep every scratch script and probe.
- Audio is git-ignored and never committed. Commit scripts, JSON results, report and progress with
  `git commit -m ... -- <explicit paths>` (check `git diff --cached --stat` first; shared index; never `git add -A`, never
  `git stash`), conventional message ending `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`, then push.
- No subagents. Don't edit vendored `abc_native.py`. Tests (if any) only via
  `.venv-music/bin/python -I -m pytest ...`.
- Return: the answer letter per part, per-arm medians, commit hash, what you wrote outside commits, concerns.
