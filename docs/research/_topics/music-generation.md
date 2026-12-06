## Music generation (ComfyUI onboarding playground)

**Status:** surveyed 2026-07-16, delta 2026-12-06; no experiments run yet.
**Current belief:** **ACE-Step 1.5 turbo** is the pick — MIT license,
active repo, native in ComfyUI core since v0.12.0 (Feb 2026), and
generates a full 4-minute song in **<10 s on an RTX 3090** (our shard
class). Audio runs through the same LATENT + KSampler machinery as our
image pipelines (denoise dial = audio-to-audio, like img2img), which is
why this thread exists: it's the onboarding exercise for a new
photobooth dev — fast feedback, low stakes, same mental model.

**2026-12-06 delta:** still ACE-Step 1.5 turbo AIO; ComfyUI still marks it
"(Recommended)" and nothing changed in its file/template/node IDs. Two new
song models went native in core: **MiniMax Music 3** (v0.33.0, community
license with attribution) and **YuE2-3B** (v0.36.0, CC BY-NC weights, writes an
editable ABC score first; tops its own benchmark). Both are much slower than
ACE turbo, so they're the "what's next" section of the guide, not the core
exercise. No LeVo 3, no new Stable Audio; Khala renamed Shao.

**Community check (2026-12-06):** hands-on users rate YuE2 ≈ MiniMax
Music 3 above ACE-Step on sound (low confidence, Reddit unreachable), but
ACE-Step is the only one with seconds-per-try speed, a clean ComfyUI bug
record and a permissive license. Decision: **no pivot**; the onboarding
guide was rewritten in place on ACE-Step with a model-choice table and an
optional YuE2 score-editing exercise.

Runner-ups: Tencent LeVo 2 sounds best but is non-commercial-licensed
and its repo/HF access was flaky at survey time; Stable Audio 3 Small
is the zero-GPU instrumental/SFX fallback (native day-0 in core).
Dead/superseded: YuE, DiffRhythm, MusicGen, ACE v1 wrapper packs.

### Read-first

- [`2026-07-16-oss-music-generation-comfyui.md`](../2026-07-16-oss-music-generation-comfyui.md)
  — the full survey: 2026 model landscape (ACE-Step 1.5, LeVo 2,
  HeartMuLa, Khala, Muse, Stable Audio 3), licenses, ComfyUI native
  support matrix, core audio nodes, official templates, custom-node
  pack liveness, 3090 fit. **Start here.**
- [`2026-12-06-music-gen-comfyui-update.md`](../2026-12-06-music-gen-comfyui-update.md)
  — delta: MiniMax Music 3 and YuE2 native in core, frontend menu changes,
  App Mode, real ACE template contents. Sources archived in
  `sources/2026-12-06-music-gen/`.
- [`2026-12-06-music-gen-community-reception.md`](../2026-12-06-music-gen-community-reception.md)
  — community sentiment on YuE2 / MiniMax Music 3 vs ACE-Step, and the
  no-pivot decision. Sources in `sources/2026-12-06-music-gen-community/`.

### Next steps

- Pull `ace_step_1.5_turbo_aio.safetensors` onto the shard, load the
  official `audio_ace_step_1_5_checkpoint` template, generate first
  song via the REST API (same driver pattern as
  `scripts/photobooth_sweep/driver.py`).
- Fold into the new-dev onboarding guide as the hands-on ComfyUI
  exercise — done 2026-07-16, rewritten 2026-12-06:
  `docs/onboarding/comfyui-basics-music.md`.
- Time ACE-Step and YuE2 in native ComfyUI on the 3090 shard (no
  post-September numbers exist for that card).

### Cross-thread

- [[reference-comfyui-shard-runbook]] — the Windows 3090 host this
  would run on
- `_topics/photobooth-sweep.md` — the pipeline the onboarding leads to
