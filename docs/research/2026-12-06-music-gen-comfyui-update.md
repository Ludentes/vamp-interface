---
status: live
topic: music-generation
---

# Music generation and ComfyUI audio: delta since the July survey

Research date: 2026-12-06. This is a delta on
[`2026-07-16-oss-music-generation-comfyui.md`](2026-07-16-oss-music-generation-comfyui.md),
which still stands except where noted here. Method: one web sweep plus direct
inspection of our local ComfyUI (v0.45.0-23, git 2026-11-13: `comfy_extras/`
source, the installed templates package 0.11.107, the frontend bundle 1.59.1).
Raw sources, the fetch log and the agent's full report are in
[`sources/2026-12-06-music-gen/`](sources/2026-12-06-music-gen/report.md).
Motivation: refresh the onboarding guide `docs/onboarding/comfyui-basics-music.md`.

## Verdict

**The ACE-Step 1.5 turbo AIO checkpoint is still ComfyUI's recommended path and
still the right onboarding exercise.** docs.comfy.org still marks it
"(Recommended)", and the file, template ID (`audio_ace_step_1_5_checkpoint`)
and node IDs are unchanged. It is also the only one of the native song models
that is both permissively licensed and fast enough (official claim: under 10 s
per song on an RTX 3090) for a tight learning loop. ACE-Step has shipped no new
version since v0.1.8 (2026-05-18), but the repo is active (15.5k stars, push
2026-11-08).

## New native song models

| Model | Weights | In ComfyUI core | License | Notes |
|---|---|---|---|---|
| **MiniMax Music 3** | 2026-08-07 | v0.33.0 (use ≥v0.33.1, VRAM fix) | MiniMax-Music3 Community License: MIT-like, attribution required in products, >US$20M-revenue companies need permission | 8B+0.6B LLM + flow matching, ≤5 min, 32 kHz, ~22 GB with offload (third party) |
| **YuE2-3B** (m-a-p) | 2026-09-09 | v0.36.0 | code Apache-2.0; **weights CC BY-NC 4.0** + creator permission | writes an editable ABC score, then audio; 48 kHz, ≤900 s; cover mode via SheetSage2 |

Nodes: `MiniMaxMusic3TextEncode`, `EmptyMiniMaxMusic3LatentAudio`,
`YuE2GenerateABC`, `YuE2GenerateMusic`, `EmptyYuE2LatentAudio`,
`SheetSage2AudioToABC` (verified locally). Templates: `audio_minimax_music_3`,
`audio_yue2_text2music`, `audio_yue2_music_cover`, all packaged as subgraphs
(verified installed locally).

Graph pattern new to these two: the language-model node outputs `seconds`,
which is wired into the Empty…Latent node, so the planner decides song length.
ACE-Step 1.5 does not do this; there you set duration by hand on both the
encoder and the latent.

Quality: the only post-July ranking found is YuE2's own SongBench (not
neutral): YuE2 6.73 (6.96 best-of-8, level with Suno v5/v6), LeVo 2 6.32,
MiniMax Music 3 6.28, HeartMuLa 6.25, ACE-Step 1.5 6.01. No independent
hands-on review after July was found.

Speed: no 3090 timings were found for YuE2 or MiniMax Music 3. Third-party
YuE2 numbers: RTX 4080, 197 s of audio in 95 s; RTX 5090, a 75 s song in 40 s
(custom node pack, not the native nodes). Either way that is an order of
magnitude slower than ACE-Step turbo.

## Unchanged or minor

- No LeVo 3 / SongGeneration 3. The Tencent repo still returns 404, the HF
  card 401.
- No new Stable Audio model. Stable Audio 3 gets maintenance commits only.
- Khala was renamed **Shao** (no push since 2026-07-23). HeartMuLa released
  **MuLaCover** (Apache-2.0, September). StepAudio 3 Music: paper only, no
  weights found (unverified).
- Core: torchaudio dependency removed in v0.38.0. ACE-Step's planner LM got
  CUDA graphs. No audio nodes renamed.
- Third-party ACE/SongGen node packs (ACE-Step-ComfyUI, ComfyUI_SongGeneration,
  FL-SongGen) have had no pushes since spring: still dead, still unnecessary.

## ComfyUI frontend changes that touch the guide

Verified by grepping the installed frontend bundle 1.59.1, not by clicking
through the UI:

- The top menu is the Comfy logo menu with **File / Edit / View / Help**.
  There is no "Workflow" menu any more.
- Templates open from the left-sidebar **Templates** button, or logo menu →
  Browse Templates, or View → Browse Templates. The ACE-Step template's title is
  **"ACE-Step 1.5 Music Generation AIO"**. The category is "Audio" in our
  templates (0.11.107); upstream 0.11.126 (2026-12-04) splits it into **"Music &
  SFX"** and **"Speech & Voice"**.
- Export (API) is **File → Export (API)**, or the workflow tab's menu.
- Opening or dragging an API-format JSON still loads it. Whether it
  auto-lays-out the graph is unverified.
- **App Mode** (frontend ≥1.41.13) is the new official way to present a
  workflow: logo menu → Enter app mode, then a four-step builder (inputs,
  outputs, preview, default view). An **Apps** sidebar tab (Beta) holds
  `.app.json` files.
- The real ACE-Step 1.5 AIO template also contains `ModelSamplingAuraFlow`,
  `ConditioningZeroOut`, a `PrimitiveNode`, and saves with `SaveAudioAdvanced`.
  Defaults: KSampler 8 steps, cfg 1, euler/simple, 120 s.
  `TextEncodeAceStepAudio1.5` exposes seed, bpm, duration, timesignature,
  language, keyscale and advanced LM settings (`generate_audio_codes`,
  cfg_scale, temperature, top_p/k, min_p). Its tooltip says to turn
  `generate_audio_codes` off when feeding existing audio in.

## Versions

Local v0.45.0 (git 2026-11-13); latest upstream tag v0.47.0 (2026-12-02).
Minimums: ACE-Step 1.5 ≥v0.12.0, Stable Audio 3 ≥v0.22.0, MiniMax Music 3
≥v0.33.1, YuE2 ≥v0.36.0. Local meets all of them. The repo moved to
`Comfy-Org/ComfyUI` (the old URL redirects).
