---
status: live
topic: music-generation
---

# Community reception of YuE2 and MiniMax Music 3 vs ACE-Step 1.5

Research date: 2026-12-06. Question: the onboarding guide
(`docs/onboarding/comfyui-basics-music.md`) teaches ComfyUI through
ACE-Step 1.5. Two newer models went native in ComfyUI core since July
(see [`2026-12-06-music-gen-comfyui-update.md`](2026-12-06-music-gen-comfyui-update.md)).
If the community rates them better, should the guide be rewritten around
one of them? Kirill's stated preference: rewrite rather than settle for
small edits if another model is better.

Method: one research agent swept HN (Algolia API, 10 threads), GitHub
issues on the three model repos and Comfy-Org/ComfyUI (~45 threads with
comments), Hugging Face discussions (41 threads), the Artificial
Analysis Music Arena v1.1 (via two write-ups), and ~15 blogs, Civitai
posts and reviews. Full report with quotes, URLs and engagement:
[`sources/2026-12-06-music-gen-community/report.md`](sources/2026-12-06-music-gen-community/report.md);
raw pages, API dumps and flattened threads in the same directory.

**Coverage gap:** Reddit was unreachable (403 on the JSON endpoints,
WebFetch refuses the domain). All Reddit opinion here is second-hand
through blogs. Sound-quality conclusions are therefore low-confidence.

## Decision

**No pivot. The guide stays on ACE-Step 1.5 turbo and was rewritten in
place**, with a model-choice section and an optional YuE2 exercise.

The onboarding criteria are: under ~30 s per try on a 3090, sounds good
enough to hook a newcomer, native ComfyUI with no custom nodes, a working
denoise exercise. Against them:

- **Speed decides it.** ACE-Step: ~20 s per song on a 3090 after
  ComfyUI's February fix (19 s LM + 1 s diffusion), 8 s warm on a 4090.
  YuE2: ~1 min per 3-min song on a 4090/4080, no 3090 timing found, and
  roughly 1 run in 3–4 degenerates into cacophony taking 4–5× longer.
  MiniMax Music 3: minutes per song on every consumer GPU, measured
  (3090 ≈1.55 s compute per audio second via diffusers; 5090 native
  ≈real time; others report 4–12 min).
- **Reliability.** ACE-Step has a clean NVIDIA record in native ComfyUI
  since February. YuE2 has a trail of CPU fallback on older cards, queue
  hangs, int8 noise. MiniMax needs PyTorch cu130 and launch flags, plus
  a ~15 GB download.
- **License.** YuE2 weights are CC BY-NC and its monetisation questions
  are unanswered upstream; ACE-Step is MIT (though the weights repo
  still lacks a LICENSE file, promised by a maintainer on 11-09).
- **Teaching value.** ACE-Step exposes bpm/key/duration/seed and hits
  exact durations. All three use KSampler + LATENT + VAEDecodeAudio
  (verified in local templates), so the core lesson transfers.

## Sound quality

Low confidence: **YuE2 ≈ MiniMax Music 3, both ahead of ACE-Step.**

- **YuE2** has the loudest hands-on enthusiasm and the most activity
  (HN launch 109 pts / 101 comments; 132 repo issues since September;
  many apps, node packs, LoRAs, merges). Called "the only local tool
  challenging Suno". Recurring complaints: bland composition, the same
  young female voice, rock/metal drifting to pop/country, unreliable
  instrumentals, truncated songs. Lots of self-promotion in its HF
  discussions; discounted.
- **MiniMax Music 3** is the top open-weights model in the only blind
  panel (AA Music Arena v1.1), but that board didn't include YuE2 or
  ACE-Step as far as the write-ups show. Polished mix, "emotionally
  flatter", ends songs early, can't do consistent instrumentals, no
  audio input. Interest faded after August.
- **ACE-Step 1.5** is consistently third on raw sound ("Suno 3.5–4",
  robotic vocals, rigid drums) and first on lyric reliability, control
  and speed.
- No other model has been crowned. LeVo 2, HeartMuLa, Shao: almost no
  hands-on discussion.

## Open items

- Measure native-ComfyUI timings on the 3090 shard for ACE-Step (post-
  September CUDA-graph work) and YuE2. Not run on 2026-12-06: the local
  5090 was busy with another job and the shard is production.
- Check that audio-to-audio with `generate_audio_codes` off behaves as
  the guide says (community reports say "off" alone mostly yields
  silence for text-to-music; the guide only uses it with an input
  latent).
- Re-check Reddit if a fetch route appears; three r/StableDiffusion
  threads are known only second-hand (comments/1wc2rf0, 1wgorug,
  1weuhip).
