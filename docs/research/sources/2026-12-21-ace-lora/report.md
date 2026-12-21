# ACE-Step LoRAs for a natural cover voice: what exists, how to train, does it fit us

Date: 2026-12-21. Sources were saved at read time under this folder (`raw/`, `text/`, `cards/`, `fetch-log.jsonl`). Reddit was not tried. Forum and issue opinions are second-hand and marked as such. Nothing was run on the GPU and no weights were downloaded. For three adapters only the safetensors headers were read, using HTTP range requests.

## Answer in short

- **No ready-made LoRA gives a natural, consistent, neutral singing voice for ACE-Step 1.5 turbo.** About 100 public 1.5 LoRAs exist, almost all genre or style adapters. The few vocal ones are a hoarse male "filter" voice, a LeVo-2-distilled a cappella behaviour adapter, a DPO "refine" adapter, an official Chinese folk female-singer LoRA (non-commercial), and six untested single-singer adapters trained on VocalSet/GTSinger. None comes with evidence about timbre consistency or naturalness.
- **Training one is cheap and well-supported.** The official Gradio trainer and the community Side-Step CLI both work. 16–20 GB VRAM is enough, and with LoKr a run takes minutes to about an hour. Our 5090 is plenty. The dataset is audio + `.lyrics.txt` + caption/BPM/key per clip. Guides suggest 8–20 consistent songs and 500–800 epochs.
- **ComfyUI already loads 1.5 LoRAs on our AIO checkpoint** with the stock LoRA loader, both PEFT and LyCORIS/LoKr. One gotcha: plain PEFT files carry no alpha, so ComfyUI applies them at alpha/rank = 1, which is half the trained strength for the usual r64/a128. Export with Side-Step's `export` command or double the strength.
- **Would a voice LoRA survive our cover setup?** Unknown, and it needs a spike. In our cover setup, K=2 keeps about 10% of the guide signal in the start latent and the LoRA'd DiT does the remaining denoising. A LoRA shifts the denoiser's prior, so it can plausibly move the *timbre* (fine spectral detail). It is much less likely to fix the *flat, stepwise pitch line*, which is coarse structure that survives the noised start. My expectation: partial help on timbre, no help on pitch micro-contour. This is inference, not evidence.
- **Recommendation: don't train yet.** First run the cheaper backlog fixes: a humanised guide, `--timbre-ref` set to ACE's own plain take, voice wording in the caption. If timbre is still synthetic after those, train a **self-distilled LoRA on ACE's own best plain takes** (one consistent voice we choose, no real person copied). Train on turbo for our pipeline, or on base and test on turbo. As an optional zero-training probe, first try the CC-BY VocalSet single-singer adapter in ComfyUI at a few strengths. Skip downloading genre LoRAs.

## Existing LoRAs

### ACE-Step 1.0 (3.5B): not usable on 1.5

ACE 1.0 is a different 3.5B architecture, so its LoRAs don't load on 1.5. The 1.5 DiT is a 2B decoder with `layers.N.{self,cross}_attn`, and ComfyUI keeps separate key maps for `ACEStep` and `ACEStep15` (`/home/newub/w/ComfyUI/comfy/lora.py`, lines 325 and 402).

- **RapMachine / Chinese rap LoRA** (official; Apache-2.0; ~1k downloads), released 2025-05: https://huggingface.co/ACE-Step/ACE-Step-v1-chinese-rap-LoRA (card saved as `ace10-rapmachine-card`). It targets hip-hop style and vocal variety. Its 1.0 README lists RapMachine as released: https://raw.githubusercontent.com/ace-step/ACE-Step/main/README.md
- A handful of community 1.0 adapters: tarn59 psychedelic funk, HiiragiLee "affectscore", and Civitai 1.0 genre LoRAs. All are genre adapters with no voice focus.

### ACE-Step 1.5 (2B, and XL 4B): what is on the Hub and Civitai

Base-version tags matter. Adapters are tied to the 2B family (base/sft/turbo) or to XL 4B, and XL adapters will not load on our 2B turbo AIO.

| Adapter | Base it was trained on | What it changes | License | Size / downloads | Notes |
|---|---|---|---|---|---|
| TTS-AGI/acestep-vocals-lora https://huggingface.co/TTS-AGI/acestep-vocals-lora | v15-base (root); turbo variant C and SFT variant D in subfolders | Removes the backing track when the prompt describes only a voice (accompaniment 0.188 → 0.084, n=40, p=0.017) | Apache-2.0 | r128, ~446 dl | Trained on 1,314 **LeVo 2-generated** a cappella clips: a precedent for distilling one generator's vocal behaviour into ACE. The turbo variant raised lyric recall 0.644 → 0.781. The card says outright that it does not improve pitch, musicality or diction, and that "style flattening at scale 1.0" (the timbre-LoRA failure mode) was not measured. Warns that `dcw_enabled=True` (the default) wrecks CFG checkpoints. |
| DanielMarius dms-vocalset-f3-clean-single-singer-ace15-base-200e https://huggingface.co/DanielMarius/dms-vocalset-f3-clean-single-singer-ace15-base-200e-20260806 | v15-base | One VocalSet female singer (F3) | CC-BY-4.0 (VocalSet) | r32, 44 MB, ~26 dl | No samples, no evaluation. Siblings: a "clean lyrical female" turbo adapter (100 epochs, Adafactor, CC-BY-4.0) and GTSinger English alto-2 turbo adapters (100 and 800 epochs; **CC BY-NC-SA**). Published 2026-09; a single author, essentially unused. |
| DisturbingTheField raspy-vocal-and-instrumental-5-LoRAs https://huggingface.co/DisturbingTheField/ACE-Step-v1.5-raspy-vocal-and-instrumental-5-LoRAs | trained on base, author used it on turbo | The author's own hoarse cold-ridden voice (7 wavs, 58 MB, 1200 epochs) plus an instrumental LoRA and merges | MIT | ~873 dl, several forks | Author calls it a "filter", to be used at scale 0.2–0.7. It makes songs calmer and sadder and shifts instruments too. Trained on a 16 GB RTX 3080 Ti laptop. The point for us: **a few minutes of one voice is enough to shift ACE's vocal character.** |
| artificialguybr/AceStep_Refine_Redmond https://huggingface.co/artificialguybr/AceStep_Refine_Redmond | v15-turbo | DPO preference refinement: "musicality, arrangement coherence, vocal character" | MIT | r96, 132 MB | Claims about 70% blind A/B win rate (self-reported). Ships a ComfyUI single-file export with alpha tensors. Limitation noted on the card: "some sparse prompts may produce less stable vocal timbre". |
| ACE-Music/ACE-Step-v1.5-chinese-new-year-LoRA https://huggingface.co/ACE-Step/ACE-Step-v1.5-chinese-new-year-LoRA | Ace-Step1.5 | Emulates a famous Chinese folk female singer plus folk instruments; 12 songs, ~1 h on an A100 | creativeml-openrail-m; "commercial use prohibited" | ~438 dl | The maintainer (ChuxiJ) cites this as proof that "the LoRAs we officially released can replicate vocal timbres" (https://github.com/ace-step/ACE-Step-1.5/issues/66). This is real-artist imitation and not usable for us. |
| kemendev/russian-pop-lora https://huggingface.co/kemendev/russian-pop-lora | v15-turbo | 19 Russian pop/estrada tracks, trigger `russian_pop` | none stated | r64, 176 MB, 0 dl | Copyrighted source material, no license. Only notable as a Russian-language example. |
| ruslanmusinrusmus/russianrap-v2-lora | Ace-Step1.5 | 308 Russian rap tracks | none | r64 | Same caveat. |
| ryanontheinside/* (about 70 repos, 2B and XL) e.g. https://huggingface.co/ryanontheinside/rap-acestep1.5-v1 | v15-turbo 2B / XL | Genre LoRAs (rap, jazz, pop, folk…), each with a trigger word | none stated | r64, ~88 MB, ~300–470 dl each | Trained on 12 **synthetic** tracks each. Genre only. |
| Others: tarn59 super_eurobeats (1.5k dl), bdsqlsz qinglong LoKr (SFT), mdmachine XL Regrind (XL turbo, NC), smoki9999 lofi / folk metal, Nepali folk, Naija rhythms (NC) | mixed | Genre / style | mixed | | No voice focus. |
| Civitai (API search saved as `civitai-api-*.json`) | mostly 1.5 / XL | ~30 ACE LoRAs: citypop, eurobeat, techno, phonk, "Relaxed style Asian female vocals" (XL), a Гражданская оборона band LoRA (real-artist imitation) | Civitai terms | 100–1k dl | Nothing neutral and natural-voiced for 2B turbo. |

Hub-wide picture: the HF API search for "acestep" / "ace-step" (`raw/hfapi-search-*.json`) gives about 100 LoRA repos. Top downloads are only around 1.5k–4.4k, so the ecosystem is small and genre-heavy.

### ComfyUI compatibility with our `ace_step_1.5_turbo_aio.safetensors`

- Stock ComfyUI handles ACE 1.5 adapters in `comfy/lora.py` (lines 402–407, added in commit `ab1050bec`, "Support ace step 1.5 base model loras", 2026-02-03). It maps `base_model.model.<key>` to `diffusion_model.decoder.<key>` for PEFT, plus `lycoris_*` for LoKr/LoHA. `LoraLoaderModelOnly` on the AIO model should therefore work. No dedicated node is needed.
- Headers read for TTS-AGI, DanielMarius and Refine Redmond all use `base_model.model.layers.N.{self_attn,cross_attn}.{q,k,v,o}_proj.lora_{A,B}.weight`, which matches that map. All three target self- **and cross-attention** only.
- **Alpha gotcha (from reading the code, not tested):** PEFT stores alpha in `adapter_config.json`, not in the safetensors file. ComfyUI's `comfy/weight_adapter/lora.py` uses scale 1.0 when no alpha tensor is present. A typical r64/α128 ACE adapter therefore runs at **half strength** in ComfyUI at strength 1.0. To fix it, use Side-Step's `export` command (README: "Convert PEFT LoRA/DoRA adapters to the single-file .safetensors format ComfyUI expects"), a ready ComfyUI file (as Refine Redmond ships), or set strength = α/r.
- ACE's own Gradio loader requires the adapter directory basename to contain no dots, and refuses INT8 quantization (TTS-AGI card; Side-Step "Using Your Adapter").

## How to train an ACE-Step 1.5 LoRA

### Official trainer (Gradio "LoRA Training" / "Train LoKr" tabs, plus an HTTP API)

Source: https://raw.githubusercontent.com/ace-step/ACE-Step-1.5/HEAD/docs/en/LoRA_Training_Tutorial.md

- **Data per clip:** audio (`.wav/.flac/.mp3/...`), `name.lyrics.txt` (accurate, ideally with `[Verse]`/`[Chorus]` tags), and optionally `name.json` with `caption, bpm, keyscale, timesignature, language` or a `name.caption.txt`. BPM and key should come from a tool (Key-BPM-Finder), not the LM, which hallucinates them. Captions can come from the 5Hz LM auto-label or Gemini. Keep `genre_ratio` = 0. The trigger tag has "limited effect".
- **Steps:** scan the folder, review, (auto-label), save the dataset JSON, preprocess to tensors (restart Gradio between stages to free VRAM), train, then load the LoRA (no LM / "thinking" during LoRA generation).
- **Hardware:** 16 GB minimum, 20 GB+ recommended, about 17 GB in use. README: "8 songs, 1 hour on 3090".
- **Hyperparameters:** LoRA lr 1e-4, batch 1 × grad-accum 4. Epochs: about 500 for ~100 songs, about 800 for 10–20 songs. LoKr lr 0.03, dim 64 / α 128, DoRA on by default, "an hour → 5 minutes". `training_shift` 3.0 is the turbo value.
- **Known flaw:** the upstream trainer samples only the 8 discrete turbo timesteps for every variant (Side-Step "Shift and Timestep Sampling" doc), which is wrong for base/SFT.

### Side-Step (community CLI/GUI, linked from the official docs)

Sources: https://github.com/koda-dernet/Side-Step, plus the docs bundled at https://github.com/ace-step/ACE-Step-1.5/tree/main/docs/sidestep (`text/sidestep-*`).

- It samples timesteps the way the models were trained (continuous logit-normal, μ −0.4 / σ 1.0 from `config.json`) and uses 15% CFG dropout. It auto-detects base/sft/turbo. Since 1.1.1, turbo training also uses continuous sampling (discrete is optional).
- Adapters: LoRA (stable; default r64/α128), LoKr, LoHA, DoRA, OFT. Two-pass preprocessing (VAE + text encoder about 3 GB, then DiT encoder about 6 GB). Trains in about 7–10 GB with gradient checkpointing, plus an 8-bit optimizer.
- Epoch guidance: 1–10 songs → 200–500; 10–50 songs → 100–200; 50+ songs → 50–100. Watch the TensorBoard loss.
- It has a gradient-sensitivity `estimate` mode for choosing target modules, and a ComfyUI `export` command.
- **Inference must match:** turbo uses shift 3 and 8 steps; base/SFT use shift 1 and 50 steps.
- Side-Step needs the official HF checkpoints (`acestep-v15-turbo` / `-base`), not our ComfyUI AIO file. That is a later download, which this task did not allow.

### Other trainers and guides

- RunComfy AI-Toolkit guide (saved as `runcomfy-aitoolkit-guide`): 8–20 songs aimed at **one target such as a single vocal identity**, where data consistency and caption accuracy matter more than hyperparameters. https://www.runcomfy.com/trainer/ai-toolkit/ace-step-1-5-lora-training
- Rentry Side-Step guide https://rentry.co/s8fg8ber (the raw endpoint needs an access code, so that failure is logged; the HTML page is saved).
- Community recipe in issue #805 (lethanner, second-hand): preprocess in Gradio, then train the DiT in Side-Step; "**base model only, forget about turbo**" for new sounds; default rank; lr 1e-4; CFG dropout 0; 3–5 minutes of an isolated recording of the new sound is enough. https://github.com/ace-step/ACE-Step-1.5/issues/805
- ComfyUI's own `comfy_extras/nodes_train.py` LoRA trainer is image-oriented, and its use on ACE audio latents is untested.

### Turbo vs base: train where, apply where?

The evidence conflicts. All of it is second-hand except the TTS-AGI card.

- Maintainer ChuxiJ in #434: base is "not recommended for LoRA fine-tuning — it's meant for full-parameter training"; LoRA on base may break CFG logic. https://github.com/ace-step/ACE-Step-1.5/issues/434
- Contributor 1larity in #728: train and generate on the same model. Several users say base-trained LoRAs "work well on turbo", and a Discord consensus is quoted as "base is the one model to rule them all… doesn't work the other way". https://github.com/ace-step/ACE-Step-1.5/issues/728
- The TTS-AGI card trained separate turbo/base/SFT variants and calls each one "bound to the checkpoint it was trained on".
- lethanner (#805): turbo "is incapable of learning anything new". This was for a *new instrument*. A voice inside ACE's existing range is a smaller ask.
- DanielMarius and kemendev trained directly on turbo. DisturbingTheField trained on base and used the result on turbo.

**For us:** we generate with turbo. Training on turbo is the straightforward choice for a voice ACE can already produce, since self-distillation teaches nothing new. Train a base variant in parallel only if the turbo one shows no effect.

## Evidence about voice and timbre consistency

- **For:**
  - The official CNY LoRA (12 songs) is claimed to replicate a singer's timbre (#66, maintainer).
  - The maintainer in #776 lists "LoRA fine-tuning — train custom voice models using your own vocal samples" and says direct RVC-style voice cloning is not supported. https://github.com/ace-step/ACE-Step-1.5/issues/776
  - DisturbingTheField's 7-file hoarse-voice LoRA audibly shifts vocals (author's claim).
  - A user in #728: 50 songs of one singer gave "quite good" results, while a 200-song style set was mediocre.
- **Against / caution:**
  - **#1115:** a LoRA trained on 83 carefully CLAP/F0-filtered female-only segments of one singer (turbo and XL-turbo, r64, 50–300 epochs) still produced a **male** voice at inference. No answer; closed as stale. A voice LoRA can fail to take over the voice. https://github.com/ace-step/ACE-Step-1.5/issues/1115
  - #1326: deep bass/baritone prompts are weakly followed even with a style LoRA.
  - #642: a user could not get a hoarse older-man voice from prompting. https://github.com/ace-step/ACE-Step-1.5/issues/642
  - The TTS-AGI card names "style flattening at scale 1.0" as the documented failure mode of timbre LoRAs.
  - The DisturbingTheField and Kwisss reports (#728) say a vocal LoRA also changes mood and instruments, and that mixed datasets "toast" the instrumentation.
- **Overfitting:** small single-voice sets need many epochs (500–1200), and LoRAs leak into arrangement and mood. Lower scale (0.2–0.7) is the common workaround. With fewer than about 10 clips, expect memorisation of phrases (TTS-AGI notes its own evaluation could not detect memorisation).
- **Consent / licensing:** official tutorials and cards warn against imitating real artists. The CNY LoRA is research-only and non-commercial. GTSinger is CC BY-NC-SA plus an indemnity clause (`text/gtsinger-license.txt`). VocalSet is CC-BY-4.0, but it is mostly vowels, scales and long tones with few lyric excerpts (`raw/vocalset-zenodo-record.json`), a poor match for lyric-conditioned training. That matches the user's rule that we should not copy a real person.

## Fit for our cover setup

Mechanics: the melody comes from FSQ melody codes, and the start latent is a noised guide (K=2 keeps about 10% of the guide signal; see `docs/music-backlog.md`). The backlog's own analysis says the start latent, not the codes, carries the guide's timbre, pitch micro-contour and room.

- A LoRA on the DiT attention layers, including cross-attention to the caption, lyric and timbre encoders, changes how the remaining roughly 90% of denoising fills in detail. Timbre and breathiness are fine-grained and decided late, so a LoRA has a plausible lever there. The flat stepwise pitch line is decided early and is anchored by the guide latent and the melody codes, so a LoRA probably won't humanise it. If the synthetic impression comes mostly from the pitch line, a LoRA won't fix it. This is an inference to test.
- A LoRA trained on plain text2music clips has never seen cover conditioning (melody codes + noised start). Whether it keeps its effect in the cover path is unknown. Check that the melody copy score does not drop.
- The cheap order of attack is unchanged: (1) humanised guide, (2) `--timbre-ref` = separated vocal of ACE's own plain take, (3) voice wording in the caption, (4) LoRA.

## Recommendation

1. **Don't train now.** Run the backlog's guide-side fixes and the timbre-ref test first. They are cheaper and target the same lever.
2. **Optional zero-training probe (about 30 min, when the GPU is free):** download one small CC-BY adapter (DanielMarius VocalSet "clean lyrical female" turbo, 44 MB, r32). Load it with `LoraLoaderModelOnly` on the AIO at strengths 0.5 / 1.0 / 2.0 (remember the alpha factor; read `adapter_config.json` for α/r). Render one K=2 cover clip and one plain clip per strength, and listen for whether the voice changes at all inside the cover path. This answers "does a voice LoRA survive our cover setup" before we spend on our own data. Skip it if a VocalSet voice is unacceptable for the song even as a probe.
3. **If a LoRA is needed, train our own by self-distillation:**
   - **Data:** 15–30 of ACE's own *plain* (non-cover) takes that the listener rates natural, all one voice (same caption voice description, same register, ideally the same language as the song). Use 30–60 s each, 10–20 minutes in total. Include the stem-separated vocal of a few clips, like the "isolated recording" tip in #805. The lyrics are our own, so they are exact.
   - **Captions:** one consistent long prose voice description (TTS-AGI style: register, vibrato, attack, mic distance) and no trigger-only captions; `genre_ratio` 0.
   - **Trainer:** Side-Step, LoRA r64/α128 attention-only, lr 1e-4, batch 1 × accum 4, continuous timesteps, a few hundred epochs (dataset under 20 clips → 300–500), saving every 25–50 epochs, on **turbo**. Optionally also on base, to compare on turbo. Export to ComfyUI format.
   - **Cost:** training at about 17 GB takes under 1 h per run on the 5090 (LoKr runs take minutes).
   - **Gate:** an A/B of LoRA vs no LoRA on K=2 covers with locked seeds. Measure melody copy score (must not drop), lyric recall (must not drop), the guide-copy check (should drop), and a listener verdict on "synthetic".
   - **Risks:** #1115-style no-effect; flattening and mood or arrangement leakage at high scale; and baking ACE's own artefacts into the voice. The data is ACE's own output, so the LoRA can only make ACE more consistently itself; it cannot add realism ACE doesn't already have.
   - This route copies no real person and has no licensing friction (ACE output, our lyrics).
4. **Don't use:** 1.0 LoRAs (incompatible), XL adapters (wrong model size), real-artist LoRAs (CNY, Russian pop/rap, the Civitai band LoRA), or GTSinger-derived adapters if the work could ever be commercial.

## Open questions a spike must answer

- Does a voice LoRA change the voice in the K=2 cover path, or does the noised start dominate?
- Is the remaining "synthetic" impression timbre (where a LoRA can help) or pitch micro-contour (where it can't)?
- Does a turbo-trained LoRA work at 8 steps / shift 3 in our ComfyUI graph, and what ComfyUI strength corresponds to PEFT scale 1.0?
