# Spike brief: channel split — which ACE input route carries the band's word cost? (2026-12-22)

Question: with a band guide, are the words lost through the codes/hints route or through the noised-start latent?
ACE cover mode takes the guide twice (`docs/research/2026-12-22-ace-cover-input-math.md`, *The process as equations*):
the cover node (`AceStepCoverControl`, input `guide`) turns it into 5 Hz codes → hints, and with `--noise-start K` the
sampler (`KSamplerAdvanced`, `latent_image`) starts from the same guide latent, noised (17 % guide at K=3). In
`exp_output/ace_ru_cover/scripts/run_cover.py` both come from node 11 (one VAEEncodeAudio of one guide).

## Arms (jazz, K=3, the 8 production seeds)
Make a scratch copy of run_cover.py in this folder (do not edit the original) with `--start-guide G2.json`: a second
LoadAudio + VAEEncodeAudio whose latent feeds `KSamplerAdvanced.latent_image`, while node 11 (the `--guide`) still
feeds the cover node. Check both guides have the same length and time origin (same build, same `shift_s` and
`seconds`); refuse otherwise.
- S1: codes from the voice-only guide (spike_jazz_words A1 guide), start latent from the D2 guide (carved, no bass;
  spike_carve_bass).
- S2: codes from the D2 guide, start latent from the voice-only guide.
- References (do not re-run): both voice-only A1 0.818; both D2 0.705 (spike_carve_bass); C1 0.647.

## Pre-registered answers
(a) S1 ≈ voice-only and S2 ≈ D2: the band costs words through the codes; the start latent may carry the band (then
also report whether S1 keeps swing); (b) S2 ≈ voice-only and S1 ≈ D2: the cost is through the start latent; (c) both
in between: both routes; (d) neither differs from the references beyond seed spread; (e) could not find out.
"≈" means the median within the two references' seed ranges and nearer one reference. Report mix swing and the
score-guided vocal swing, aas coverage and kappa too.

## Control
First, re-make D2 seed 2 with the scratch driver given the same guide for both routes (`--start-guide` = `--guide`) and
confirm recall within 0.03 of the stored D2 seed-2 value. That checks the scratch driver equals the original.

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
  started; never pkill. Port 8244 as in run_cover.py.
- Archive: everything in `exp_output/fundamentals_acceptance/spike_channel_split/`; progress.md after each milestone;
  report.md with the per-take table and the answer letter. Keep every scratch script.
- Do not change anything under `scripts/` or the original run_cover.py. Audio is git-ignored. Commit with
  `git add -- <paths>` then `git commit -m ... -- <paths>` (shared index; never `git add -A`, never `git stash`),
  message ending `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`; push.
- No subagents. Return: answer letter, medians per arm (recall, Whisper, skipped, kappa, aas, mix swing, vocal swing),
  control result, commit, files outside commits, concerns.
