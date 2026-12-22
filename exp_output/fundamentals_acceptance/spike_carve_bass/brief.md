# Spike brief: carved guide with the bass kept out from under the singing (2026-12-22)

Question: once the band is carved under the voice (C1, recall 0.647, 0 skipped, aas 0.896), does also removing the
bass's notes from the sung windows bring jazz recall to the voice-only level (0.818)?
Background: read `exp_output/fundamentals_acceptance/spike_carve/report.md` and its scripts (reuse them), and
`docs/research/2026-12-22-ace-cover-input-math.md` (*Carved guide on jazz*; the jazz band changes the codes' pitch
digits in 73 % of sung windows vs 44 % for modal; bass+kit 0.19 < kit only 0.31 in spike_thin_band).

## Arms (jazz draft, K=3, the 8 production seeds)
- D1: carved band with the carve range extended down to 0 Hz, so the bass is pulled under the voice while she sings
  and left alone in the gaps. Build with a scratch wrapper in this folder that sets
  `scripts.music_symbolic.guide.CARVE_RANGE_HZ = (0.0, 8000.0)` before calling `guide.main()` (do not edit scripts/).
  The gate must pass; record the guide JSON's "clearance".
- D2: carved band with no bass at all: the piano stem re-rendered without the bass notes (comping/right hand only; see
  how spike_thin_band rendered its bass-only stem and do the complement), plus the kit, default carving.
- Reference (do not re-run): C1 0.647; A1 vocal-only 0.818; baseline 0.091; B2 kit only 0.306.

## Pre-registered answers
Words kept = K=3 median recall >= 0.70 and median skipped 0.
(a) D1 keeps words — the bass under the singing is the remaining cost, a duck suffices; (b) only D2 keeps words — any
bass costs words; (c) both improve on C1 but < 0.70; (d) neither beats C1 beyond seed spread; (e) could not find out.
Also report mix swing and the score-guided vocal swing for both arms.

## Control
Re-make C1 seed 2 and confirm recall within 0.03 (note: the A1 control needed a second fresh server last time; record
both if so).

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
- Lyrics: use `data/song_spec/lyrics/umka_jazz.ru.txt` exactly as C1 did, so D1/D2 compare cleanly with C1.
- ComfyUI port: `run_cover.py` uses 8244.

## Rules
- Time-box 1.5 h. ComfyUI under `systemd-run --user --scope -p MemoryMax=32G` with `--cache-none`; stop only the PID you
  started; never pkill. A CPU job (`encode_codes.py`) is running; leave it alone.
- Archive: everything in `exp_output/fundamentals_acceptance/spike_carve_bass/`; progress.md after each milestone;
  report.md with the per-take table and the answer letter. Keep every scratch script.
- Do not change anything under `scripts/`. Audio is git-ignored. Commit with `git add -- <paths>` then
  `git commit -m ... -- <paths>` (shared index; never `git add -A`, never `git stash`), message ending
  `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`; push.
- No subagents. Return: answer letter, medians per arm (recall, skipped, kappa, aas, mix swing, vocal swing), gate
  numbers, commit, files outside commits, concerns.
