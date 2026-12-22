# Spike brief: combine a voice-guided and a band-guided pass (2026-12-22)

Question: can a jazz cover keep voice-only word recall and still get the band guide's groove by combining the two?
Ideas and the pre-registered bar: `docs/research/2026-12-22-ace-cover-input-math.md`, *Combining a voice-guided and a
band-guided pass*. References (do not re-run): V1 voice-only with the stress-fixed lyrics
(`spike_voice_newlyrics`, recall median 0.806, mix swing 1.095); D2 carved band without bass (`spike_carve_bass`,
0.705, mix swing 1.361). Compare seed-paired with
`exp_output/fundamentals_acceptance/diagnosis_recall/paired/paired.py` (add the new arms to its ARMS table in a copy
in this folder; do not edit the original).

## Part 1, CPU: stem mix (arm M)
For each seed 1–8: vocal stem separated from the V1 take; instrumental = the D2 take minus its separated vocal (or the
separator's instrumental output if it has one). Mix them at the D2 take's vocal-to-band level. Report per seed: the
onset alignment between the V1 vocal and the D2 instrumental (cross-correlation lag of onset envelopes per phrase,
in ms), harness recall on the mix, and mix swing. Keep the mixes (git-ignored audio).

## Part 2, GPU: guide switch by step (arms E1, E2)
A scratch copy of the spike_channel_split driver (`spike_channel_split/scripts/run_cover_split.py`) with two cover
nodes (`AceStepCoverControl`): one on the V1 voice-only guide, one on the D2 guide. Start latent from the V1 guide,
noised at K=3 as in the recipe. Two chained `KSamplerAdvanced` on the same 8-step schedule: the first from step 3 to
step S using the voice model, `return_with_leftover_noise` enabled; the second from S to the end using the band model,
`add_noise` disabled. Both guides must share length and time origin; refuse otherwise.
- E1: S = 5 (2 voice steps, 3 band steps).
- E2: S = 6 (3 voice steps, 2 band steps).
- Control first: the chained driver with the voice model on both halves, at S = 5, seed 2, must reproduce the stored V1
  seed-2 recall within 0.03 (checks that chaining equals one sampler).

## Pre-registered answers
(a) an arm keeps words (paired against V1: median diff ≥ −0.03 and recall median ≥ 0.78) and reaches mix swing
≥ 1.25: adopt it; (b) words kept but swing not raised: the band steps add timbre, not groove; (c) swing raised but
words lost; (d) neither; (e) could not find out. Answer separately for M, E1 and E2. For M also report whether
alignment drift is audible risk (any phrase lag > 40 ms).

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
- Time-box 2 h. ComfyUI under `systemd-run --user --scope -p MemoryMax=32G` with `--cache-none`; stop only the PID you
  started; never pkill or killall. Port 8244. Run the harness with the GPU visible.
- Archive in `exp_output/fundamentals_acceptance/spike_combine/`; progress.md after each milestone; report.md with the
  per-seed tables and the answer letters. Keep every scratch script. Do not change `scripts/` or any original driver
  or lyric file. Audio git-ignored. Commit with `git add -- <paths>` then `git commit -m ... -- <paths>` (never
  `git add -A`, never `git stash`), message ending `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`; push.
- No subagents. Return: answer letters, per-arm medians (recall, Whisper, skipped, kappa, aas, mix swing, vocal swing),
  paired diffs vs V1, M alignment summary, control result, commit, files outside commits, concerns.
