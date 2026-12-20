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

**ACE Music V1 Flash (2026-12-19):** new open model, native in core
v0.49.0 (12-15), self-reported top open SongBench, commercial-use licence
with a $500k notice threshold. Not adopted as the core exercise: in
ComfyUI it takes tens of seconds to minutes per song, it can't run the
audio-to-audio denoise exercise, and it is a week old with open bugs. It
replaces YuE2 as the guide's optional score-editing exercise. Nerdy
Rodent's pipeline added two lessons: a **core LLM prompt helper**
(`TextGenerateV2` + Gemma 4 E4B: image → lyrics/caption, now an exercise
in the guide) and the plan-seed vs render-seed split. Post-production
(stems, Seed-VC/RVC voice conversion, mixing) is custom nodes only, so the
guide mentions it but has no exercise for it.

**Post-production packs reviewed (2026-12-20, static only):** NexusTools'
voice changer is CosyVoice3 (30 s cap), not Seed-VC; MusicTools and
TTS-Audio-Suite's RVC fail *open* (errors return the input audio);
everything is batch-1 and drops to mono at conversion; most model
downloads are unpinned. Proposed first pipeline: kijai Mel-Band RoFormer →
MusicTools DSP → RVC (TTS-Audio-Suite, installed with a constraints file,
not Manager) → recombine. **First run (2026-12-20, 3090 shard):** the whole
chain takes 25–32 s for a 2-minute song. RVC first failed silently: its
requirements.txt omits librosa and others, which install.py adds. The
pack's RMVPE download was too slow and was replaced by a pinned `hf
download`. EN and RU lyrics both come through (Whisper check).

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
- [`2026-12-19-ace-music-flash-nerdy-rodent-comparison.md`](../2026-12-19-ace-music-flash-nerdy-rodent-comparison.md)
  — ACE Music V1 Flash, Nerdy Rodent's 2026-12-18 pipeline, what the guide
  missed. Transcript in the private hub repo; cards in
  `sources/2026-12-19-ace-music-flash/`.
- [`2026-12-20-music-post-production-node-review.md`](../2026-12-20-music-post-production-node-review.md)
  — static review of the five post-production node packs (separation,
  DSP, RVC, Seed-VC), pipeline-building patterns, ranked upgrades. Pins
  and per-pack reviews in `sources/2026-12-20-music-post-nodes/`.

- [`2026-12-20-music-studio-pipeline-design.md`](../2026-12-20-music-studio-pipeline-design.md)
  — **current direction.** Stop the generate→separate→convert→remix
  scatter-gather; copy studio practice: one song spec (MIDI), piano
  rendered from it, guide vocal sung from it (DiffSinger/OpenUtau CHiAKi),
  RVC (with four bug fixes) as session singer. Built on four code+paper
  reviews in `sources/2026-12-20-music-pipeline-arch/` and
  `sources/2026-12-20-conditioned-vocal/`.

### Next steps

- Pull `ace_step_1.5_turbo_aio.safetensors` onto the shard, load the
  official `audio_ace_step_1_5_checkpoint` template, generate first
  song via the REST API (same driver pattern as
  `scripts/photobooth_sweep/driver.py`).
- Fold into the new-dev onboarding guide as the hands-on ComfyUI
  exercise — done 2026-07-16, rewritten 2026-12-06:
  `docs/onboarding/comfyui-basics-music.md`.
- Time ACE-Step, ACE Music Flash (needs ≥ v0.49) and YuE2 in native
  ComfyUI on the 3090 shard (no ComfyUI numbers exist for that card).
- Studio-style pipeline (2026-12-20 design): patched-RVC arm in the A/B
  round, then a one-verse symbolic spike, then a one-hour ACE lego lottery.
- Post-production pipeline: done 2026-12-20 (see the shard-run doc). Left:
  a listening test, an RVC fail-open assertion in the driver, the ACE Music
  Flash variant, and Seed-VC.

### Cross-thread

- [[reference-comfyui-shard-runbook]] — the Windows 3090 host this
  would run on
- `_topics/photobooth-sweep.md` — the pipeline the onboarding leads to
