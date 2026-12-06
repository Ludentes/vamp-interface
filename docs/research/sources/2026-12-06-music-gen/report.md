# Research agent report — music-gen + ComfyUI audio, 2026-07-16 → 2026-12-06

Saved verbatim-in-substance by the parent session from the subagent's handback
(the subagent was blocked from writing this file itself). Parent spot-checked
against local ComfyUI v0.45.0-23 on 2026-12-06: the six new node IDs exist in
`comfy_extras`; `audio_ace_step_1_5_checkpoint.json` node types are exactly
CheckpointLoaderSimple, ConditioningZeroOut, EmptyAceStep1.5LatentAudio,
KSampler, MarkdownNote, ModelSamplingAuraFlow, PrimitiveNode, SaveAudioAdvanced,
TextEncodeAceStepAudio1.5, VAEDecodeAudio; templates audio_minimax_music_3,
audio_yue2_text2music, audio_yue2_music_cover are installed.

## Headline

- **The tutorial's core path is still the official one.** docs.comfy.org still
  marks ACE-Step 1.5 turbo AIO "(Recommended)": same file
  (`ace_step_1.5_turbo_aio.safetensors` → `models/checkpoints/`), same template
  `audio_ace_step_1_5_checkpoint`, node IDs unchanged (local
  `comfy_extras/nodes_ace.py`). Docs still say Cover/Repaint "coming soon",
  still claim <10 s on RTX 3090.
- **No new ACE-Step version** (no 1.6/2.x). Last release v0.1.8 (2026-05-18).
  Repo alive: 15.5k stars, push 2026-11-08.
- **Two new open-weights song models, native in ComfyUI core:**
  - **MiniMax Music 3** — weights 2026-08-07; core since v0.33.0
    (2026-08-13), v0.33.1+ recommended (VRAM fix). 8B+0.6B LLM + flow-matching
    stage; songs up to 5 min at 32 kHz; upstream 2-GPU, single-GPU in ComfyUI.
    License: MiniMax-Music3 Community License — MIT-like, but commercial
    products must display "MiniMax-Music3"; companies >US$20M annual revenue
    need permission.
  - **YuE2-3B** (m-a-p) — weights 2026-09-09; core since v0.36.0
    (2026-09-15). Generates an editable ABC score first, then audio; 48 kHz, up
    to 900 s; covers via SheetSage2. License: code Apache-2.0, weights
    CC BY-NC 4.0 + creator permission (individuals may monetise outputs;
    companies need a license). Repo `multimodal-art-projection/YuE` now hosts
    YuE2 (13.9k stars, push 2026-11-01).
  - Nodes: `MiniMaxMusic3TextEncode`, `EmptyMiniMaxMusic3LatentAudio`,
    `YuE2GenerateABC`, `YuE2GenerateMusic`, `EmptyYuE2LatentAudio`,
    `SheetSage2AudioToABC`.
  - Templates: `audio_minimax_music_3`, `audio_yue2_text2music`,
    `audio_yue2_music_cover` — all wrapped in subgraphs.
  - New pattern: the LM node outputs `seconds`, wired into the Empty…Latent
    node. ACE-Step 1.5 does not do this.
- **No LeVo 3 / SongGeneration 3, no new Stable Audio model.** Tencent repo
  still 404, HF card 401. Stable Audio 3: maintenance commits only.
- **Smaller:** Khala renamed **Shao** (no push since 2026-07-23). HeartMuLa
  released **MuLaCover** (Apache-2.0, Sep). StepAudio 3 Music: paper only, no
  weights found (unverified).
- **Quality ranking** (YuE2's own benchmark — not neutral). SongBench Avg:
  YuE2 6.73 (6.96 best-of-8, level with Suno v5/v6), LeVo 2 6.32, MiniMax
  Music 3 6.28, HeartMuLa 6.25, ACE-Step 1.5 6.01. No independent hands-on
  review after July found.
- **Speed:** ACE-Step 1.5 <10 s/song on 3090 (official, not reproduced by us).
  YuE2 third-party: RTX 4080, 197 s audio in 95 s; RTX 5090, 75 s song in
  40.2 s (custom node pack, not native nodes). MiniMax Music 3 ≈22 GB with
  offload (third party). Not found: 3090 timings for YuE2/MiniMax, 5090 timing
  for ACE-Step.
- **Core housekeeping:** torchaudio dependency removed (v0.38.0). ACE-Step
  planner LM got CUDA graphs. No audio nodes renamed.

## ComfyUI frontend (grepped installed bundle 1.59.1, not clicked)

- Logo menu has **File / Edit / View / Help**; no "Workflow" menu.
- Templates: left-sidebar **Templates** button, logo menu → Browse Templates,
  or View → Browse Templates. docs.comfy.org's "Workflow → Browse Workflow
  Templates" looks out of date.
- Export (API): **File → Export (API)**, also the workflow tab menu.
- Drag/open of API-format JSON still loads (`isApiJson` → `loadApiJson`).
  Auto-layout claim unverified.
- **App Mode** — new official way to present a workflow (frontend ≥1.41.13).
  Logo menu → Enter app mode → 4-step builder (inputs, outputs, preview,
  default view). **Apps** sidebar tab (Beta) for `.app.json`.
- Export (Workflow Image) needs frontend ≥1.61.4; ours is 1.59.1.
- Template categories: installed templates 0.11.107 have one **"Audio"**
  category; upstream 0.11.126 (2026-12-04) splits into **"Music & SFX"** and
  **"Speech & Voice"**. Master pins 0.11.126; latest tag v0.47.0 pins 0.11.123.

## Stale claims in docs/onboarding/comfyui-basics-music.md

1. "local install is v0.18.1" → local **v0.45.0** (git 2026-11-13); latest
   upstream tag **v0.47.0** (2026-12-02). ≥v0.12.0 requirement still holds.
2. Add: MiniMax Music 3 ≥v0.33.0 (v0.33.1+), YuE2 ≥v0.36.0. Stable Audio 3
   ≥v0.22.0 still correct.
3. "Workflow → Browse Templates → Audio → ACE-Step 1.5 (checkpoint)" wrong
   three ways: menu path (see above); title is **"ACE-Step 1.5 Music
   Generation AIO"**; category "Audio" here, "Music & SFX" on newer installs.
   Suggest: open Templates and search the title.
4. "Workflow → Export (API)" → **File → Export (API)** / workflow tab menu.
5. Drag-`.api.json` import still works; auto-layout unverified.
6. Presenting: add **App Mode / App Builder** and Apps sidebar.
7. Graph walkthrough: real template uses **`SaveAudioAdvanced`**, plus
   **`ModelSamplingAuraFlow`**, **`ConditioningZeroOut`**, a `PrimitiveNode`.
   Defaults: KSampler 8 steps, cfg 1, euler/simple, 120 s.
8. `TextEncodeAceStepAudio1.5` also has seed, bpm, duration, timesignature,
   language, keyscale + advanced (generate_audio_codes, cfg_scale, temperature,
   top_p, top_k, min_p). Its `duration` should match the latent `seconds`.
9. Audio-to-audio still valid; node tooltip says turn `generate_audio_codes`
   off when feeding audio in. `ReferenceTimbreAudio` is the alternative.
10. `comfyanonymous/ComfyUI` redirects to `Comfy-Org/ComfyUI`.
11. Both "Where to go deeper" links return 200. Consider adding YuE2 and
    MiniMax Music 3 docs pages.
12. July survey misses YuE2, MiniMax Music 3, Khala→Shao, new benchmark order.

## Liveness (gh api, 2026-12-06)

| Repo | Stars | Last push |
|---|---|---|
| ACE-Step-1.5 | 15,545 | 11-08 |
| YuE (YuE2) | 13,887 | 11-01 |
| MiniMax-Music3 | 1,065 | 10-26 |
| heartlib | 3,853 | 11-19 |
| MuLaCover | 140 | 12-03 |
| Shao (ex-Khala) | 440 | 07-23 |
| SongGeneration | 404 | — |
| stable-audio-3 | 919 | 11-25 |
| stable-audio-tools | 3,924 | 11-01 |
| ComfyUI | 150,155 | 12-06 |
| workflow_templates | 1,572 | 12-06 |
| ComfyUI_frontend | 2,150 | 12-06 |
| ACE-Step-ComfyUI | 89 | 03-01 (stale) |
| ComfyUI_SongGeneration | 164 | 03-21 (stale) |
| FL-SongGen | 61 | 04-25 (stale) |

## Files

This dir: `progress.md`, `fetch-log.jsonl` (52 fetches, 1 failure: Tencent HF
API 401), `raw/` `text/` `cards/` (~50 sources), `gh/` (31 GitHub API
outputs), `scratch/grep_frontend.py`, `scratch/audio_templates_from_index.py`.
