---
status: live
topic: music-generation
---

# RVC A/B round 1: cleaned input, settings, and the four bug fixes


> **Correction after code review (2026-12-20, same day).** Kimi K3.1 Pro reviewed the scripts
> (`exp_output/music_pipeline_shard/review/kimi-review-ab1.md`), and I checked each claim against the server logs:
> - **No faiss index was loaded in any arm.** Every conversion logs "Could not open Faiss index file … File index was
>   empty". The workflows asked for `index_mode: auto`, and auto-detection found nothing. So `index_rate` (0.75 vs
>   0.40) changed nothing: S0 and S1 differ only in `protect`. F3 (k=8) never ran, and S4 tests F1, F2, F4, F5 and F6
>   only. The first shard runs (run2/run3) used the same loader, so they also ran without an index.
> - **The fcpe arms are verified.** The stock server log (`logs/comfy-ab-20261220-132758-fix0.out.log`) shows "Loading
>   FCPE model" with no fallback. The stdout logs of the second and third servers are not empty; only the first one
>   is.
> - **The mastered click counts are ungated.** "Mastered in-signal clicks are 0–6" below should read "mastered clicks
>   (ungated) are 0–6".
> - Robustness bugs in the runner are listed under *Backlog from the code review*. None of them changed this round's
>   numbers. All 16 arms report success, and the fixed arms differ from S1 in the expected ways: peak and brightness.

## Question

The first shard songs (`2026-12-20-music-pipeline-shard-run.md`) had clicks and a harsh, metallic voice. The
post-processing pass (`2026-12-20-music-postprocessing-approach.md`) did not remove them, so they had to be fixed
upstream. This round asks three things:

1. Does cleaning the vocal before RVC help? Cleaning here means a better separation, then de-reverb.
2. Do the community-recommended RVC settings help? Those are a lower index rate, more consonant protection, and a
   different pitch tracker.
3. How much of the damage comes from the four silent bugs found in TTS-Audio-Suite's RVC
   (`sources/2026-12-20-music-pipeline-arch/report-rvc.md`)?

Kirill approved running it on the shard ("Yes" to running the round there, 2026-12-20). The bug-fix version was added
after the architecture review.

## Setup

**Songs.** The two existing ACE-Step songs: EN `run2_en` and RU `run3_ru`. Both are 120 s piano ballads in the style of
a Chopin nocturne, seed 66.

**Vocal inputs.** Each arm uses one of two vocals:

| Tag | What it is | How it was made |
|---|---|---|
| `orig` | The vocal from the first run | kijai MelBand RoFormer (Kim vocals, fp16 weights, fp32 compute), the same file RVC saw in run2/run3 |
| `clean` | A newly separated, de-reverbed vocal | python-audio-separator 0.49.1 in its own venv. First Kim FT2 bleedless (unwa) separates the song (39 s on the 3090). Then the anvuew "less aggressive" de-reverb keeps the `noreverb` stem (12 s). Script: `scripts/music_pipeline_shard/clean_vocals.py` |

The third planned cleaning step was dropped before the run. Gabox denoise-debleed is an *instrumental-target* model:
its config targets `Instrumental`, and on vocals it scores SDR ≈ 0. My stem picker would have kept its non-target
output. Its 913 MB download had also stalled at 123 MB.

**RVC arms.** Every arm uses the voice `Sayano.pth` (v2, 40 kHz, community model with no stated licence; internal test
only), ContentVec `content-vec-best`, pitch 0, 44.1 kHz output, and the pack's native segmentation (custom chunking
off).

| Arm | index_rate | protect | rms_mix | f0 | Server |
|---|---|---|---|---|---|
| `S0old` | 0.75 | 0.25 | 0.25 | rmvpe | stock (what run2/run3 used) |
| `S1rmvpe` | 0.40 | 0.33 | 0.25 | rmvpe | stock |
| `S2fcpe` | 0.40 | 0.33 | 0.25 | fcpe | stock |
| `S4fixed` | 0.40 | 0.33 | 0.25 | rmvpe | `RVC_FIXES=1` |

The `S3crepe` arm was dropped before the run. In this code mangio-crepe has no unvoiced detection, so `protect` does
nothing and breaths get a sine excitation.

**The `RVC_FIXES=1` patch.** `scripts/music_pipeline_shard/patch_rvc_fixes.py` applies it, and the diff is in
`scripts/music_pipeline_shard/rvc_fixes.diff`. It is gated by an environment variable, so stock behaviour is untouched
when the variable is unset. It contains six fixes:

- **F1:** coarse-pitch bins use f0_max 1100 Hz, the value used in training, instead of 1600. The old value put the
  pitch input 2.5–5.4 semitones off.
- **F2:** ContentVec features come from `hidden_states[12]`, not `[11]`. That is the layer the voice was trained on;
  the code had an off-by-one.
- **F3:** faiss retrieval uses k=8 with inverse-square weights, as upstream does, instead of k=1.
- **F4:** the output is peak-normalised only on overflow, not always to 0.99.
- **F5:** a fixed seed (1234) for the VITS prior sample. Stock output is not reproducible run to run.
- **F6:** the RMVPE voicing threshold is 0.3 instead of 0.03, and the rmvpe and fcpe f0 tracks get a 5-frame median
  filter.

**Mastering.** Every RVC output goes through the same `postprocess.py` v1 chain (declick, high-pass, dynamic EQ,
de-ess, compression, level match, reverb send, bus compression and limiting, two-pass loudnorm to −14 LUFS / −1 dBTP).
All arms are mixed with the same MelBand instrumental from their run, so the arms differ only in the vocal.

**Runner.** `scripts/music_pipeline_shard/run_ab.ps1` runs detached on the shard (launched with `launch.ps1`, which
uses `Win32_Process Create`). It patches the pack, copies the inputs, starts the isolated ComfyUI on 8189 with
`RVC_FIXES=0`, queues the stock arms, then restarts with `RVC_FIXES=1` and queues the fixed arms. The fixed arms have
the same node parameters as S1, so ComfyUI's cache would otherwise serve S1's result to S4. The restart prevents that.

Locally, `ab_prepare.sh` lays the files out and masters every arm, and `ab_eval.py` scores them and builds the
blind folder. Each RVC arm took 4.1–6.6 s end to end on the 3090: fcpe about 4.2 s, rmvpe about 5.2 s.

## Metrics

All metrics are computed by `scripts/music_pipeline_shard/analyze_audio.py` unless noted.

- **corr_in:** correlation between the RVC output and its input vocal, used as a fail-open guard. The first run's
  fail-open output scored 0.99999. Converted audio scores near 0.
- **clicks (all):** sample-to-sample jumps larger than 120× the local median jump, in 2048-sample windows, with events
  merged within 10 ms. **This detector is confounded.** It also fires on any onset after near-silence, because the
  local median there is tiny.
- **clicks (in signal):** `gated_clicks.py` keeps only events whose preceding 50 ms is within 20 dB of the file's RMS,
  so onsets after silence are excluded. Use this column for clicks.
- **2–6k:** energy in 2–6 kHz as dB relative to the file's total energy, computed with a Welch PSD. This is our proxy
  for harshness. It cannot tell harshness from brightness.
- **TP:** true peak in dBTP, from a 4× oversampled peak.
- **m.*:** the same metrics on the mastered mix; LUFS is integrated loudness (pyloudnorm).

## Results

Raw metrics are in `exp_output/music_pipeline_shard/ab1/ab_metrics_public.json` and `gated_clicks.json`. The audio is
git-ignored.

| Lang | Arm | corr_in | clicks all | clicks in signal | 2–6k dB | TP dBTP | master clicks | master 2–6k | master LUFS | master TP |
|---|---|---|---|---|---|---|---|---|---|---|
| en | INPUT orig | | 15 | 2 | −17.6 | −1.71 | | | | |
| en | INPUT clean | | 55 | 3 | −17.5 | −2.94 | | | | |
| en | clean S0old | −0.033 | 41 | 10 | −13.5 | −0.01 | 4 | −14.3 | −14.0 | −5.1 |
| en | clean S1rmvpe | −0.032 | 43 | 11 | −13.4 | −0.08 | 5 | −14.2 | −14.0 | −5.29 |
| en | clean S2fcpe | 0.000 | 42 | 14 | −14.1 | 0.0 | 4 | −14.8 | −14.0 | −5.37 |
| en | clean S4fixed | 0.005 | 50 | 15 | −10.7 | −2.65 | 1 | −13.3 | −14.0 | −0.98 |
| en | orig S0old | −0.034 | 39 | 13 | −12.7 | +0.14 | 5 | −14.5 | −14.0 | −5.56 |
| en | orig S1rmvpe | −0.031 | 36 | 10 | −12.8 | +0.02 | 6 | −14.4 | −14.0 | −4.99 |
| en | orig S2fcpe | −0.025 | 31 | 9 | −13.9 | −0.08 | 4 | −15.2 | −14.0 | −5.17 |
| en | orig S4fixed | 0.016 | 39 | 13 | −10.3 | −1.3 | 2 | −13.1 | −14.0 | −0.99 |
| ru | INPUT orig | | 21 | 6 | −14.1 | −1.9 | | | | |
| ru | INPUT clean | | 82 | 24 | −14.1 | −2.69 | | | | |
| ru | clean S0old | 0.043 | 66 | 17 | −14.0 | −0.03 | 0 | −15.5 | −13.9 | −0.99 |
| ru | clean S1rmvpe | 0.044 | 65 | 15 | −14.1 | −0.08 | 0 | −15.1 | −13.9 | −0.97 |
| ru | clean S2fcpe | 0.037 | 61 | 17 | −14.1 | 0.0 | 0 | −15.1 | −13.8 | −0.95 |
| ru | clean S4fixed | −0.069 | 61 | 9 | −11.8 | −2.39 | 0 | −14.1 | −13.8 | −0.99 |
| ru | orig S0old | 0.079 | 60 | 16 | −13.5 | 0.0 | 0 | −15.0 | −13.9 | −0.99 |
| ru | orig S1rmvpe | 0.075 | 64 | 22 | −13.3 | +0.04 | 1 | −15.2 | −13.8 | −0.98 |
| ru | orig S2fcpe | 0.033 | 56 | 17 | −13.6 | −0.06 | 0 | −15.2 | −13.8 | −0.99 |
| ru | orig S4fixed | −0.031 | 57 | 13 | −11.3 | −1.57 | 0 | −14.1 | −13.9 | −0.96 |

## What the numbers say

**RVC really converted in every arm.** corr_in is below 0.08 everywhere, so there was no fail-open this time.

**Most of the "clicks" we have been reporting were not clicks.**
- The ungated counts are dominated by onsets after silence. The cleaned EN input drops from 55 events to 3 once onsets
  after silence are excluded.
- Every earlier statement that "RVC triples the clicks" (shard-run doc, post-processing doc) used the ungated detector
  and should be read with this in mind.
- In-signal, RVC still adds real events. EN goes from 2–3 in the input to 9–15 in the outputs; RU from 6 in the
  original input to 9–22 in the outputs.

**The RU cleaning chain introduced artifacts.** The cleaned RU vocal has 24 in-signal events against 6 for the MelBand
vocal. The EN cleaned vocal does not (3 against 2). So in this round the cleaning chain was neutral for EN and harmful
for RU on this metric. It did not reduce the clicks RVC adds.

**No settings arm beat the old settings clearly.**
- S0old, S1rmvpe and S2fcpe land within a few events of each other, and the stock arms are not seeded (F5), so a
  difference of 2–5 events is within run-to-run noise.
- fcpe is slightly lower on 2–6 kHz (0.5–1.1 dB) and slightly faster.

**The bug fixes changed the sound measurably, but the metrics cannot say whether for the better.**
- **Peak:** F4 works. Raw peaks are now −1.3 to −2.65 dBTP instead of pinned at 0 dBTP.
- **Clicks:** in-signal clicks are mixed: best of all RU arms on the cleaned input (9), no better than stock on EN.
- **Brightness:** 2–6 kHz energy is **2.5–3 dB higher** in every fixed arm, in both languages, for both inputs. That is
  the largest effect in the round and consistent in direction. The most likely cause is F2: layer 12 is the
  representation the voice was trained on, so the decoder reproduces the target voice's brightness. Sayano is a bright
  anime-style voice.
- **The open question:** this metric cannot tell "more accurate bright voice" from "harsher". The listening test has
  to decide.

**Mastering hides most differences.** After the chain, every arm is at −14 LUFS, mastered in-signal clicks are 0–6,
and 2–6 kHz spans only about 2 dB. (These master click counts are ungated; see the correction at the top.) EN master true peaks of about −5 dBTP for stock arms against −1 dBTP for fixed arms
come from the forced 0.99 normalisation interacting with level matching. They are not a quality difference.

## Caveats

- **The fcpe arm, first thought unverifiable, is verified.** Stock fcpe silently falls back to RMVPE if `torchfcpe`
  throws. The stock rerun's log shows FCPE loading with no fallback; see the correction at the top. Only the first
  server's stdout log was lost to buffering. `run_ab.ps1` now sets `PYTHONUNBUFFERED=1`.
- **No index was loaded.** `index_rate` and F3 were therefore not tested; see the correction at the top.
- **One take per arm and no seed on the stock arms.** Small differences are noise.
- **The 2–6 kHz energy is relative to the whole file.** It measures spectral tilt, not perceived harshness.
- **Shared instrumental.** Every master reuses the MelBand instrumental. For the `clean` arms that instrumental still
  contains whatever MelBand left behind, and the de-reverbed reverb stem is not routed back.
- **Sayano's licence is unknown.** All audio is internal.

## Listening test, step by step

The metrics leave the main question to the ears: is the fixed RVC more natural or harsher? Here is how to run the
test.

1. Open `exp_output/music_pipeline_shard/ab1/blind/en/` and `.../blind/ru/`. Each holds eight mastered songs, `A.flac`
   to `H.flac`, labelled in random order (seed 7). **Do not open `blind/KEY.json` or `ab_metrics.json` first.** They
   map letters to arms and are kept out of git until the test is done.
2. Use headphones at a fixed volume. Listen to the first chorus of each file. Mark each 1–5 on two scales:
   **clicks/crackle** (5 = none) and **voice naturalness** (5 = natural, 1 = metallic or harsh).
3. Note the single best letter and the single worst letter per language.
4. Then open `KEY.json` and write the letter-to-arm results into a new section of this doc. Commit the key and the
   scores together.

The questions the test should answer, in order:
- Is S4fixed preferred over S1rmvpe on the same input? This is the bug-fix effect.
- Is `clean` preferred over `orig` for the same arm? This is the cleaning effect.
- Does any arm sound acceptable at all? If none does, that supports the studio-style redesign
  (`2026-12-20-music-studio-pipeline-design-v2.md`), where RVC sees a clean, dry, score-sung guide vocal instead of a
  separated stem.

## Process lessons from this round

- **Use the gated click count.** Any future click count must use `gated_clicks.py`, or carry the same gate, so that
  onsets after silence are not counted.
- **`Get-ChildItem -Filter` ignores `[0-2]` ranges.** The first launch skipped all twelve stock arms without an error.
  `run_ab.ps1` now matches with `-like` and fails if nothing matches.
- **Server logs need unbuffered output when the process is killed.** Set `PYTHONUNBUFFERED=1` for any ComfyUI started
  with redirected output and stopped with `Stop-Process`.
- **Inline PowerShell over ssh breaks quoting.** Pipes, `$_` and quotes inside a one-line `powershell -Command` broke
  four times this session. Ship a `.ps1` and run it with `-File` instead (`ps_check.ps1`, `launch.ps1`).
- **Running from the controlling shell is not detached.** The first vocal-cleaning run was driven from the ssh
  session. It stalled on a download and would have died with this PC. Everything since uses `launch.ps1`.
- **Fail loud, early.** `sep_setup.ps1`'s exit-code check caught the undeclared `audioread` dependency of
  audio-separator on the first run.
- **Check what a model is trained for before chaining it.** The Gabox model was picked from its name, and it is an
  instrumental model.

## Files

- Scripts in `scripts/music_pipeline_shard/`:
  - setup: `sep_setup.ps1`;
  - cleaning: `clean_vocals.py`, `clean_run.ps1`;
  - patch: `patch_rvc_fixes.py`, `rvc_fixes.diff`;
  - workflows and run: `build_rvc_ab.py`, `run_ab.ps1`, `launch.ps1`;
  - mastering and scoring: `ab_prepare.sh`, `ab_eval.py`, `gated_clicks.py`.
- Results in `exp_output/music_pipeline_shard/ab1/`:
  - committed: `ab_metrics_public.json`, `gated_clicks.json`, `logs/` (cleaning logs, A/B status, ComfyUI stderr),
    `raw/out/*/timings.json`;
  - git-ignored: audio, `blind/KEY.json` and `ab_metrics.json` (until the listening test).

## Backlog from the code review

All of these are confirmed by reading the code. Fix them before round 2:

| Severity | File | Problem | Fix |
|---|---|---|---|
| high | `build_rvc_ab.py:36-37` | `index_mode: auto` silently loads no index | Name the index file explicitly. Fail unless the log or model reports a loaded index. First find out whether Sayano ships an `.index` file at all |
| high | `run_ab.ps1:42-51` | A failed prompt is logged, but `AB DONE` is still written | Check `$LASTEXITCODE` after each prompt; write `AB FAILED` on any failure |
| high | `run_ab.ps1:23-32` | Readiness accepts any server on 8189, possibly the old one | Wait for the old PID to exit. Fail if the new child exits. Check the port owner's PID |
| high | `ab_prepare.sh:10-13` | Takes the first FLAC in a directory without checking `timings.json` status or its file list | Read the manifest; require `success` and exactly the listed output |
| high | `clean_run.ps1:3-12` | Writes `CLEAN DONE` even after a failed language | Track failures; write `CLEAN FAILED` |
| medium | `ab_eval.py:52-64` | Missing masters give nulls, and stale blind files survive | Require every expected master. Rebuild `blind/` from empty |
| medium | `run_ab.ps1:48-49` | No `try/finally`, so an exception leaves ComfyUI running | Stop the server unconditionally |
| medium | `ab_eval.py:26-31` | The correlation guard ignores sample rate and length | Resample to a common rate; reject a length mismatch above 1 % |
| medium | `ab_eval.py:53` | Master clicks are ungated | Apply the `gated_clicks.py` gate to the masters too |
| medium | `launch.ps1:3-4` | Reports "launched" even when `ReturnValue` is not 0; the script path is unquoted | Check `ReturnValue`; quote `-File` |
| low | `patch_rvc_fixes.py:40-45` | F6 leaves the RMVPE+ threshold at 0.03 | Patch `pitch_extraction.py:285` too |
