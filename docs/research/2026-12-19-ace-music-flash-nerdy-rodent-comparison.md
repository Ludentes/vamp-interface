---
status: live
topic: music-generation
---

# ACE Music V1 Flash and Nerdy Rodent's music pipeline vs our guide

Research date: 2026-12-19. Trigger: Nerdy Rodent's video "Music in a FLASH
on your own computer in ComfyUI" (https://www.youtube.com/watch?v=nUqsqKoGe3c,
2026-12-18, 15:50). Kirill asked to compare three things against
`docs/onboarding/comfyui-basics-music.md`: the new model, his whole pipeline,
and anything the guide missed.

## Sources and where they live

This repo is public, so third-party text is kept out of git:

- **Video transcript, description, linked pages, licence text,** fetched by
  the youtube-hub session. They live in the private hub repo (`~/w/assistant`,
  commit 9648439): `youtube/raw/UC4-5v-f-xKnbi1yaAuRSi_w/20261218-nUqsqKoGe3c/`
  and `docs/research/sources/nerdy-rodent-music-2026-12-19/`. NR's featured
  workflow is Patreon-only (403) and was not obtained.
- **Our own fetches** (ComfyUI docs pages, HF discussions, HN thread, GitHub
  issues): [`sources/2026-12-19-ace-music-flash/`](sources/2026-12-19-ace-music-flash/).
  Only cards (URL, date, status, sha256) and the fetch log are committed; raw
  pages, extracted text and GitHub dumps are git-ignored and stay on this
  machine.
- **Primary evidence from code:** upstream `comfy_extras/nodes_ace.py` on
  master (node schemas); local v0.45 `comfy_extras/nodes_textgen.py` and the
  installed templates (Gemma 4 helper).

## The new model: ACE Music V1 Flash

- **What it is.** ACE's open-weights model "for local inference" (12-11).
  A Qwen3.5 2B language model turned into a looped transformer: it writes a
  YAML plan (bpm, key, metre, language), optionally an ABC score, then 25
  music tokens per second of audio; a 2B DiT and a decoder render the audio.
  Up to 10 min, 48 kHz stereo, 30 languages, instrumental when lyrics are
  empty. Caption plus lyrics are capped at 4,096 characters.
- **ComfyUI.** Native in core since PR #18379 (merged 12-11), first in
  **v0.49.0 (12-15)**. Our local v0.45 does not have it. Template **"ACE Music
  V1 Flash: Text to Music"** (`audio_ace_music_flash`, Music & SFX). One
  checkpoint, `ace_music_v1_flash_int8_convrot.safetensors`, 6.92 GB →
  `models/checkpoints/` (from `Comfy-Org/ACE-Music-V1-Flash`). Nodes:
  `AceMusicFlashGenerateABC` (writes ABC + plan, both editable strings),
  `TextEncodeAceMusicFlash` (displayed "ACE Music Flash Generate Music"; outputs
  conditioning and `seconds`), `EmptyAceMusicFlashLatentAudio`, then a standard
  KSampler (NR: 15 steps, cfg 1) and the VAE decode. Same graph shape as YuE2.
- **Docs gotchas.** There are two seeds: the Generate Music seed sets the tune
  and the plan, the KSampler seed only the waveform. Do not bypass the ABC
  node with Ctrl+B, because bypass forwards the caption into both text outputs
  and Generate Music then fails to parse it as a plan; to skip the score,
  disconnect `abc`/`plan` and set `plan_mode` to `generate`.
- **Not supported in the ComfyUI graph** (official docs): reference audio /
  voice clone, section repaint, prefix retake, streaming, stems,
  transcription. NR: "It doesn't have any of the voice changing stuff
  compared to the old ACE-Step XL 1.5." So the guide's audio-to-audio exercise
  can't move to Flash.
- **Quality (self-reported).** On WildSongBench, the YuE2 paper's own
  benchmark, Flash scores SongBench mean 6.582 vs YuE2 6.494, and the highest
  prompt adherence (Q3O 4.791) of any system in that paper's tables. ACE says
  its hosted v1 ranks first on Artificial Analysis. Nobody has reproduced
  these independently yet.
- **Speed.** ACE's claims are for its own app (vLLM, streaming): 8× real time
  on a 5090, first audio in 4.4 s, 1.2× on a 16 GB Radeon. **In ComfyUI it is
  not seconds:** the LM generates every token. Logs in ComfyUI issues show
  roughly 35–130 tokens/s, so about 3,000 music tokens for a 2-min song plus
  ~1,000 ABC tokens. One Windows user measured 188–209 s per run, inflated by
  a ~30 s stall per stage (#18591, open). A 16 GB Radeon needs tiled VAE
  decode to avoid OOM (#18409, #18475). No 3090 or 5090 ComfyUI timing found.
  Estimate: tens of seconds to a few minutes per song, against ~20 s for
  ACE-Step 1.5 turbo.
- **Licence.** ACE Music v1 Flash Community License (code Apache-2.0).
  Commercial use allowed; above US$500k annual revenue, notify the licensor in
  writing within 30 days, and continued use after 90 days needs a separate
  licence. Running it as a music-generation service for others always needs
  a separate licence. HF threads already ask for an OSI licence (#2, #16).
  Better than YuE2's non-commercial weights, worse than ACE-Step 1.5's MIT.
- **First-week reception** (thin, one week old). HN "Ace Music V1 Flash:
  Local open weight text to song" got 43 points and 68 comments, almost all a
  debate about AI music in general, with no hands-on quality reports. The 19 HF
  threads include "Terrible vocal quality — heavy artifacts", "not following
  my instructions at all" and "Ignores lyrics". The reporter of the last one
  found the fix: put descriptors in the section tags, e.g. `[Verse 1 -
  Restrained Gritty Female Rock Vocal]`. Ports appeared within days
  (audio.cpp <6 GB, Remiqora, a fuller-featured ComfyUI pack T8mars/
  Comfyui-ACE-Music-V1-Flash-T8). Core shipped five fix PRs in the first week
  (low-VRAM crash, attention crashes, loop_depth, transformers removal).
- **Hazard.** One reply in ComfyUI issue #18591 is a malware lure: it tells
  readers to paste an obfuscated `iex (irm …)` PowerShell one-liner. Anyone
  reading these threads should ignore such "fixes".

## Nerdy Rodent's whole pipeline

| Stage | What he uses | In core? | Liveness / notes |
|---|---|---|---|
| Song generation | ACE Music V1 Flash, template-shaped graph, KSampler 15 steps cfg 1 | Yes (≥ v0.49) | — |
| Prompt helper | **Gemma 4 E4B** ("int8") with saved system prompts: write a caption, write lyrics from an *image*, transcribe and rewrite lyrics from an existing *song*, edit the ABC | **Yes**: `TextGenerateV2` ("Generate Text") takes images, videos, audios and a system prompt; template "Gemma4: Text Generation"; model `gemma4_e4b_it_fp8_scaled.safetensors` 8.44 GB → `models/text_encoders/`; present in our v0.45 | Core |
| Vocal separation | Mel-Band RoFormer via ComfyUI-NexusTools | No | NexusFred/ComfyUI-NexusTools ★4 (tiny); kijai/ComfyUI-MelBandRoFormer ★270, push 2026-01 |
| Singer diarization | Nemotron 3 diarization (NexusTools), or manual click-and-drag selection | No | same tiny pack |
| Clean-up and mix | De-hiss, compressor, reverb, "music fix" genre presets | No | jeankassio/ComfyUI_MusicTools ★160, push 2026-10 |
| Voice conversion | **Seed-VC** (zero-shot, 15–20 s reference, good words, weaker likeness) and **RVC** (needs training, closer likeness, odd pronunciation); pitch −12 for female→male | No | Seed-VC packs stale (2024–2025); RVC via diodiogod/TTS-Audio-Suite ★1.3k, active |
| RVC training | TTS-Audio-Suite trainer: ~15 min of clean singing, epochs 20–75 for a test, >100 for real | No | same |

His own verdict on the voice conversion: the original Flash vocal often sounds
better, and removing the reverb makes the converted voice sound more like him.

## What our guide missed

1. **The model itself.** The guide's model table predates Flash. It belongs
   there as the commercially usable "better vocals" option, replacing YuE2
   as the suggested next step.
2. **The LLM prompt helper, which is pure core.** The guide never mentions
   that ComfyUI can run a multimodal LLM as a node. Writing lyrics from an
   image, or transcribing a song to rewrite it, and wiring `generated_text`
   into `lyrics` teaches string wiring, system prompts and multimodal inputs.
   Those are the same building blocks as prompt helpers in image pipelines.
   It needs no custom nodes and works with ACE-Step 1.5 as well.
3. **Two seeds.** ACE-Step 1.5 also has a planner seed (on the encoder) and a
   diffusion seed (KSampler); the template ties them together. The guide said
   "fixed seed = reproducible" without explaining the split, which is the
   same plan-then-render split that Flash and YuE2 expose.
4. **Prompt craft.** Use section tags with descriptors for lyric adherence.
5. **Post-production exists, but outside core.** Stems, voice conversion,
   mixing. Worth one paragraph pointing at the packs, with liveness and a
   consent note. Not an exercise: it breaks the guide's no-custom-nodes rule,
   and the key packs are tiny or stale.

## Decision

**Keep ACE-Step 1.5 turbo as the core exercise.** Flash fails the
onboarding criteria: it is not seconds per try in ComfyUI, it is a week old
with an open stall bug, it can't run the audio-to-audio denoise experiment,
and its licence is weaker. NR's own video shows the editing features live
in ACE-Step, not Flash. **Upgrade the guide** with:
- the LLM helper exercise (core, works on ACE-Step);
- the two-seeds explanation;
- the section-tag prompt tip;
- Flash in the model table, replacing YuE2 as the optional next step, with
  its ABC editing and gotchas;
- a short "after the song" paragraph on NR-style post-production;
- version notes (Flash needs v0.49).

## Open items

- Time Flash in native ComfyUI on the 3090 shard and the local 5090 (after
  updating to ≥ v0.49), alongside the pending ACE-Step 1.5 timing.
- Re-check Flash reception in a month; if independent listeners confirm the
  benchmark and the ComfyUI path gets fast, revisit the core-exercise choice.
