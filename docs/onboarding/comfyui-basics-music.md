# ComfyUI basics: hands-on with music generation

Goal: in about an hour, understand ComfyUI's mental model and generate a
full song locally. We use music instead of images because it is the
fastest feedback loop ComfyUI offers (a whole song in seconds) and it
exercises exactly the same machinery the photobooth pipeline is built
on: a model, an encoded prompt, a LATENT, a sampler, a decoder.

Last refreshed 2026-12-19 against ComfyUI v0.45.0 with frontend 1.59.1
(ACE Music V1 Flash, covered at the end, needs v0.49.0 or newer). The
evidence behind every claim here is in
`docs/research/2026-12-06-music-gen-comfyui-update.md` (what changed in
ComfyUI), `docs/research/2026-12-06-music-gen-community-reception.md`
(which model to use and why) and
`docs/research/2026-12-19-ace-music-flash-nerdy-rodent-comparison.md`
(ACE Music V1 Flash, the LLM prompt helper, post-production).

## What ComfyUI is

ComfyUI is a node-graph frontend plus execution engine for diffusion
models. Instead of a monolithic "generate" button, every generation is
an explicit **graph**: nodes (load model, encode text, sample, decode,
save) connected by typed wires. The graph *is* the workflow. It can be
saved as JSON, versioned in git, diffed, and submitted over a REST API
without the GUI at all. That last property is why this project uses it:
every experiment is a JSON file plus a Python driver.

Key vocabulary:

- **Node**: one operation (e.g. `CheckpointLoaderSimple`, `KSampler`,
  `VAEDecodeAudio`). Custom nodes are Python classes dropped into
  `custom_nodes/`. Everything in this guide uses core nodes only.
- **Workflow**: the whole graph. Two JSON formats exist, see below.
- **LATENT**: the compressed tensor the diffusion model actually works
  on. Images, video *and audio* all flow through LATENT; the model and
  VAE decide what it means.
- **Conditioning**: encoded guidance (text prompt, lyrics, ControlNet
  hints, reference audio). Produced by encoder nodes, consumed by the
  sampler.
- **KSampler / denoise**: the diffusion loop. `denoise=1.0` means
  generate from scratch; lower values start from an existing latent and
  only partially re-noise it. This one dial gives you img2img,
  audio-to-audio and (in the photobooth) the refine pass. Same
  mechanism everywhere.
- **models directory**: checkpoints go in `models/checkpoints/`, VAEs
  in `models/vae/`, and so on. Nodes find models by filename, including
  any subfolder, so a file in the wrong subfolder shows up under a
  different name and templates won't find it.
- **Subgraph**: a group of nodes collapsed into one box. Newer official
  templates ship this way; double-click to open it.

## The two workflow JSON formats

This bites everyone once, so learn it now:

- **UI format** (`*.json` saved from the GUI): includes node positions,
  groups, notes. What the graph editor loads and saves.
- **API format** (`*.api.json`, exported via **File → Export (API)** in
  the Comfy logo menu, or from the workflow tab's menu): just the
  executable graph, keyed by node id. This is what you POST to the
  server. Everything in `comfyui/workflows/` in this repo is API format.

To look at an API-format workflow in the GUI, drag the `.api.json` onto
the canvas (or open it via File → Open). The frontend recognises API
JSON and loads it. If you want a tidy presentation layout, arrange it
once in the GUI and save a UI-format copy alongside.

## Setup check

Our local install lives at `/home/newub/w/ComfyUI/` (see project
CLAUDE.md; the production shard is a separate Windows RTX 3090 box, and
guide 2 covers it). Everything here needs ComfyUI ≥ v0.12.0; the local
install is v0.45.0 as of 2026-12-06.

```bash
cd /home/newub/w/ComfyUI
grep __version__ comfyui_version.py   # want >= 0.12.0
# House rule: cap ComfyUI's RAM so a big model load can't take the
# desktop (and VS Code) down with it; oomd kills ComfyUI first.
systemd-run --user --scope -p MemoryMax=32G -p MemorySwapMax=0 \
  -p ManagedOOMMemoryPressure=kill \
  .venv/bin/python main.py --listen 127.0.0.1 --port 8188 --cache-none
```

Open http://127.0.0.1:8188.

## Generate your first song (ACE-Step 1.5)

**Why this model:** ACE-Step 1.5 turbo is the model ComfyUI itself marks
as recommended for music. It is MIT-licensed, built into ComfyUI core
(no custom nodes), and fast: about 20 s per song reported on an RTX 3090
and about 8 s on a 4090, mostly spent in its planning language model.
Newer models sound better (see *Choosing a music model* below) but take
from a minute to several minutes per try, which kills the learning loop.

Download the all-in-one checkpoint (one 10 GB file holding the model,
text encoders and VAE). In the Hugging Face repo it sits inside a
`checkpoints/` folder, so download into `models/`, not
`models/checkpoints/`, or you end up with `checkpoints/checkpoints/`:

```bash
cd /home/newub/w/ComfyUI/models
uvx --from huggingface_hub hf download \
  Comfy-Org/ace_step_1.5_ComfyUI_files \
  checkpoints/ace_step_1.5_turbo_aio.safetensors --local-dir .
ls -lh checkpoints/ace_step_1.5_turbo_aio.safetensors
```

Then in the GUI open **Templates** (left sidebar; also Comfy logo menu →
Browse Templates) and search for **"ACE-Step 1.5 Music Generation AIO"**.
It is in the *Audio* category on our install and in *Music & SFX* on
newer ones. Every model ComfyUI supports natively ships a curated
template like this, with a note listing the files it needs.

The graph you'll see, and what each part teaches you:

- `CheckpointLoaderSimple` loads model, text encoder (CLIP) and VAE from
  the one AIO file.
- `TextEncodeAceStepAudio1.5` is the prompt. Main fields:
  - `tags`: style, mood, instruments, in free prose or a tag list
    (e.g. `synthwave, retro, female vocal, punchy drums`).
  - `lyrics`: with structure markers `[verse]`, `[chorus]`,
    `[bridge]`. Empty lyrics plus instrument tags gives an instrumental.
    If a model drifts from your lyrics or style, put descriptors inside
    the tags: `[Verse 1 - restrained gritty female vocal]`,
    `[Chorus - full band, powerful belting]`. Users of several of these
    models report this helps more than a longer `tags` field.
  - `bpm`, `keyscale`, `timesignature`, `language`, `duration`, `seed`:
    explicit musical controls. Few music models give you these.
  - Advanced: `generate_audio_codes` turns the planning language model
    on or off; it costs most of the time and most of the quality.
    `cfg_scale`, `temperature`, `top_p`/`top_k`/`min_p` steer that LM.
- `EmptyAceStep1.5LatentAudio`: the blank latent. Its `seconds` must
  match the encoder's `duration`. The template wires both to one
  `PrimitiveNode` so they can't drift apart; the seed is shared the
  same way (see *Two seeds* below).
- `ModelSamplingAuraFlow`: sets the noise-schedule shift (3) for this
  flow-matching model. You'll meet the same node type in image models.
- `ConditioningZeroOut`: makes the "negative prompt" an empty one. With
  a turbo model at `cfg=1` it is effectively unused, but KSampler still
  needs the input.
- `KSampler`: the diffusion loop. Template defaults: 8 steps, cfg 1,
  euler/simple, denoise 1. Fixed seed means a reproducible song, the
  same convention the photobooth uses per job.
- `VAEDecodeAudio`: latent to waveform.
- `SaveAudioAdvanced`: writes FLAC to `output/audio/` and gives you a
  player in the node.

Queue it (Ctrl+Enter). The first run is slower because it loads the 10
GB file. Then iterate on `tags` a few times to get a feel for prompt
sensitivity, and try the same tags with a different `bpm` or
`keyscale`.

**Two seeds.** This graph runs two random processes, so it has two seeds.
The encoder's `seed` drives the planning language model, which decides the
song: melody, arrangement, where the words fall. The KSampler's `seed`
drives the diffusion that renders that plan into sound. The template feeds
both from one `PrimitiveNode`. Unlink them once and change only the
KSampler seed: you get the same song with a slightly different
performance. Change only the encoder seed and you get a different song.
Every 2026 music model in ComfyUI has this plan-then-render split, and
image pipelines that use an LLM prompt helper have the same two layers.

## The one experiment that teaches the core concept

Do this before moving on; it's the whole photobooth mental model in
miniature. Take your generated song and run **audio-to-audio**:

1. Add `LoadAudio` and pick your FLAC from `output/audio/`, then add
   `VAEEncodeAudio` (wire the checkpoint's VAE into it).
2. Feed that latent into the KSampler's `latent_image` *instead of* the
   empty latent.
3. In `TextEncodeAceStepAudio1.5`, open the advanced settings and turn
   `generate_audio_codes` **off**. The node's own tooltip says to do
   this when you give it existing audio: otherwise the planner composes
   a fresh song from the tags and fights your input.
4. Set `denoise` to 0.3, then 0.5, then 0.8. Change the tags (e.g. from
   `synthwave` to `acoustic folk`).

At low denoise the song keeps its structure and melody but shifts
timbre; at high denoise only a ghost of the original survives. **This
denoise dial is exactly how the photobooth turns a photo into a
stylised portrait while keeping the person recognizable**, and how the
parent project (vamp-interface) encodes fraud-suspicion as drift from
an anchor face. One knob, three products.

Variation: instead of encoding the audio as the starting latent, run it
through `ReferenceTimbreAudio` ("Set Reference Audio") onto the
conditioning. That borrows the *sound* of the reference without
starting from its latent: conditioning versus initial state, the same
split you'll meet with image reference adapters.

## Let a language model write the prompt

ComfyUI core can run a small multimodal language model as an ordinary
node, and it is the most useful thing to add to a music graph. Nerdy
Rodent's December 2026 music video uses exactly this to write captions and
lyrics. Everything here is core; no custom nodes.

1. Open the template **"Gemma4: Text Generation"** (category *LLM*).
   Download the file its note lists, `gemma4_e4b_it_fp8_scaled.safetensors`
   (8.4 GB), into `models/text_encoders/`. Run it once as is: it describes
   an image and transcribes an audio clip.
2. Copy its `CLIPLoader` and `Generate Text` nodes into your ACE-Step graph.
   `Generate Text` takes a `prompt`, an optional `system_prompt`, and any
   number of `images`, `videos` and `audios`. It outputs
   `generated_text`. On our v0.45 install the template still uses the
   older node, labelled "Generate Text (DEPRECATED)", which takes one
   image, video and audio. It works for this exercise; add the current
   `Generate Text` from the node library if you want more inputs.
3. Give it a picture (`LoadImage` into `images`) and a prompt such as
   *"Write lyrics for a short song inspired by this image: two verses and
   a chorus, marked [verse] and [chorus]. Output only the lyrics."*
4. Convert the `lyrics` field of `TextEncodeAceStepAudio1.5` to an input
   (drag a wire onto it) and connect `generated_text`. Do the same with a
   second `Generate Text` node for `tags` (*"Describe the musical style
   that fits this image in one line: genre, instruments, mood, voice."*).
5. Queue. One click now goes from a picture to a song.

Variations worth a few minutes each:

- Feed your generated song into `audios` and ask for *"Transcribe the
  lyrics, then rewrite them as a 1960s soul song."* Then regenerate in a
  new style.
- Move the instructions into `system_prompt` and keep `prompt` for the
  request. Saved system prompts make reusable "lyricist" and "caption
  writer" nodes.

Why this matters beyond music: it is the same pattern as an LLM prompt
helper in an image pipeline. Strings are data you can wire, and a model
can generate them, so the seed of `Generate Text` joins the *Two seeds*
list above. Leave `thinking` off (the default) and keep `max_length`
modest, or the LLM step takes longer than the song.

## Presenting a workflow

Three ways, from least to most effort:

- **Templates**: for anything native, the official template is already
  a clean, annotated graph.
- **App Mode**: Comfy logo menu → *Enter app mode*. A four-step builder
  picks which inputs to expose (say `tags`, `lyrics`, `bpm`), which
  outputs to show, previews it, and sets the default view. The result
  is a simple form over the graph, good for demos to non-developers.
  Saved apps live in the **Apps** sidebar tab (beta).
- **A UI-format copy** of an API workflow, laid out by hand once and
  committed next to the `.api.json`.

## Choosing a music model (December 2026)

Five music models are now built into ComfyUI core. All of them use the
same KSampler/LATENT graph, so once you've done the ACE-Step exercise
you can open any of their templates and read it.

| Model | Sound | Speed | License | Use it for |
|---|---|---|---|---|
| **ACE-Step 1.5 turbo** | Good ("Suno 3.5–4"); vocals a bit robotic; best lyric reliability | Seconds | MIT (weights repo still lacks the LICENSE file) | Learning, iteration, anything you might ship |
| **ACE Music V1 Flash** (core ≥ v0.49, Dec 2026) | Top open model on its maker's benchmark (beats YuE2 on YuE2's own test); first-week users report vocal artifacts and ignored lyrics; too new to judge | Faster than it plays in ACE's own app; in ComfyUI tens of seconds to minutes per song, unmeasured by us | Community license: commercial use OK, written notice above US$500k revenue, separate license to run it as a service | Better vocals than ACE-Step that you can still use commercially; editing a song as sheet music |
| **YuE2-3B** (core ≥ v0.36) | Best by most hands-on accounts; can be bland, same voice, weak on rock, unreliable instrumentals | ~1 min per song on a 4090; the occasional garbage run takes 4–5× longer | **Non-commercial** weights | Best-sounding local vocals; covers; editing a song as sheet music |
| **MiniMax Music 3** (core ≥ v0.33.1) | Top open model in the one blind arena; polished mix, flat emotion, often ends early | Minutes per song even on a 5090 | Community license (credit required) | When polish matters more than turnaround |
| **Stable Audio 3** (core ≥ v0.22) | Strong instrumentals and SFX, no vocals | Small variant runs on CPU; Medium fits easily in 24 GB | Stability AI Community License | Instrumentals, sound effects |

Two things you'll notice in the ACE Music Flash, YuE2 and MiniMax
templates that ACE-Step 1.5 doesn't do:

- **The model picks the length.** Their language-model node outputs
  `seconds`, which is wired into the empty latent. The duration you type
  is only a ceiling.
- **ACE Music Flash and YuE2 plan in sheet music first.** A *Generate ABC*
  node writes the song as an editable ABC score (text) and, for Flash, a
  YAML plan (bpm, key, metre, language). The *Generate Music* node turns
  that into conditioning. YuE2's `SheetSage2AudioToABC` goes the other way,
  audio to score, which is how its cover template works.

What ACE-Step 1.5 has in ComfyUI that Flash does not: audio-to-audio and
a reference timbre. The official docs say Flash's graph supports neither
(nor repaint, retake or stems), which is one reason the core exercise
stays on ACE-Step.

**Optional exercise** (after the core one; update ComfyUI to v0.49.0 or
newer first): open **"ACE Music V1 Flash: Text to Music"**, download
`ace_music_v1_flash_int8_convrot.safetensors` (6.9 GB) into
`models/checkpoints/`, and generate once. Then change a few notes in the
`abc` text that **ACE Music Flash Generate ABC** produced and render again
with the same seeds. Hearing a melody edit come through is the clearest
demonstration that conditioning is just data you can edit. Two gotchas
from the official docs:

- Don't bypass the ABC node with Ctrl+B. Bypass forwards the caption into
  both of its text outputs, and Generate Music then fails to read the
  caption as a plan. To run without a score, disconnect the `abc` and
  `plan` wires and set Generate Music's `plan_mode` to `generate`.
- Caption plus lyrics are capped at 4,096 characters.

Time the run and compare it with ACE-Step's. The difference is why
ACE-Step stays the default for iteration.

YuE2 has the same score-first workflow and sounds comparable, but its
weights are non-commercial: don't publish its output.

## After the song: what people bolt on

Creators don't stop at the generated mix. Nerdy Rodent's December 2026
video chains the song through:
- vocal separation (Mel-Band RoFormer);
- finding where the singer is (diarization);
- de-hiss, compressor, reverb and genre "mastering" presets;
- **voice conversion** into his own voice. Seed-VC needs only 15–20 s of
  reference singing; RVC needs a trained model, about 15 minutes of clean
  singing.

All of this is **custom nodes, not core**, so it is out of scope for this
guide. Some of the packs are tiny or unmaintained. Check stars and the last
push date before installing one (see the comparison note under
`docs/research/` for the list). Convert only to voices you have
permission to use. His own verdict: the original generated vocal often
sounded better than the converted one.

We read the code of these packs (static review, nothing run yet; see
`docs/research/2026-12-20-music-post-production-node-review.md`). Three
things to know before you try them:
- **Errors can be silent.** Some of these nodes return your *input* audio
  when they fail, so a broken run sounds like "the effect did nothing".
  Keep the terminal running ComfyUI visible and read it after each run.
- **One song at a time, and expect mono.** Batches above 1 are dropped or
  mixed, and voice conversion outputs mono at its own sample rate.
- **Try voice packs in a separate ComfyUI copy first.** Some ship an
  installer that can replace PyTorch, and their `requirements.txt` can be
  incomplete. On our first run a missing library made RVC hand back the
  original vocals while ComfyUI reported success.

> Reading ComfyUI GitHub issues for help? Never run a "fix" that pastes
> an obfuscated PowerShell or shell one-liner (`iex (irm …)`, `curl … |
> sh` from a stranger). One reply in an ACE Music Flash issue thread does
> exactly that, and it is a malware lure.

## Where to go deeper

- Official audio tutorials:
  https://docs.comfy.org/tutorials/audio/ace-step/ace-step-v1-5
  and https://docs.comfy.org/tutorials/audio/ace-music/ace-music-v1-flash
  (also YuE2 and MiniMax Music 3 pages under the same section)
- Nerdy Rodent, "Music in a FLASH on your own computer in ComfyUI"
  (2026-12-18): https://www.youtube.com/watch?v=nUqsqKoGe3c. ACE Music
  Flash, an LLM prompt helper and voice conversion, in 16 minutes. His
  finished workflow is Patreon-only; everything in this guide is free.
- All audio templates: https://comfy.org/templates/tag/audio/
- App Mode: https://docs.comfy.org/interface/app-mode
- Our field notes: `docs/research/_topics/music-generation.md` (start
  here), with the July survey and the December updates linked from it.
- Next guide: [Working on ComfyUI with Claude](comfyui-with-claude.md):
  driving all of this from code instead of the GUI.
