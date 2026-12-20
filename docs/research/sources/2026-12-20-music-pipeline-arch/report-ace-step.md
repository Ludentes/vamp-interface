# ACE-Step 1.5 in ComfyUI: architecture review, paper vs code, and pipeline options

Sources: local ComfyUI at `eee59185f`; upstream `ace-step/ACE-Step-1.5`, shallow clone at `2e59c9d0` (2026-12-14); the ACE-Step 1.5 tech report (arXiv 2602.00744v3); the ACE-Step v1 paper (arXiv 2506.00045). Each claim is tagged [code], [web] or [inference]. Upstream paths are relative to the clone (`.../repos/ACE-Step-1.5/`). ComfyUI paths are relative to `/home/newub/w/ComfyUI/`.

## What matters most

1. **Lyrics are skipped mainly because the plan is too short for the words.** Three things in the code make this likely:
   - **The code budget is fixed.** The 5 Hz LM must emit exactly `duration*5` codes. `min_tokens = max_tokens = duration*5`, and the generate call passes `min_tokens` as `max_tokens` [code `comfy/text_encoders/ace15.py:245-247, 353`]. It cannot extend the song to fit the lyrics.
   - **The lyrics do not fit in 120 s.** About 18 sung lines at 66 bpm is about 2 bars per line, roughly 7.3 s, so about 130 s of singing plus the intro and outro [inference]. The LM has to drop material.
   - **ComfyUI's LM CFG never pushes on the lyrics.** The negative prompt reuses the same caption and lyrics with an empty think block [code `ace15.py:227-229, 254-258, 267`]. So `cfg_scale=2.0` only strengthens bpm/key/duration. Upstream calls this the "legacy" design and replaced it: its uncond prompt is the literal `NO USER INPUT`, so CFG strengthens caption and lyrics [code `acestep/llm_inference.py:89, 1737-1800`].
   - **ComfyUI also closes the assistant turn with `<|im_end|>` before the codes** [code `ace15.py:261`]. Upstream keeps the turn open on purpose: "closing … the model treats as end-of-turn rather than 'codes go here'" [code `llm_inference.py:1781-1788`].
   - **Cheapest fixes, in order:** duration 150–180 s or shorter lyrics; then a patched TextEncode with the upstream uncond prompt and open assistant turn; then best-of-N LM seeds ranked by a lyric-coverage score.
2. **Repaint, lego (add a track) and extract exist in the model, but stock ComfyUI cannot reach them.** `forward()` hard-codes `chunk_masks=ones` and `src_latents=x` [code `comfy/ldm/ace/ace_step15.py:1121-1137`]. Upstream builds the mask and source per task [code `acestep/core/generation/handler/conditioning_masks.py:46-107`]. Lego, extract and complete run only on the **base** models (50 steps, CFG), not turbo [code `acestep/constants.py:76-90`; web README model table].
3. **The timbre (voice) reference is tied to cover mode in ComfyUI.** "Set Reference Audio" sends the same latent to the timbre encoder and to the cover source, sets `is_covers=True`, and drops the LM audio codes [code `comfy/model_base.py:2697-2717` with `ace_step15.py:1102-1108`]. So you cannot have "LM-planned song + this singer's timbre" with stock nodes. Upstream keeps the timbre reference (`reference_audio`) separate from the source (`src_audio`) [code `acestep/openrouter_adapter.py:335`].
4. **The clipping comes from the decode step.** The VAE output is unbounded (`final_tanh=False`) [code `comfy/ldm/audio/autoencoder.py:264`]. `VAEDecodeAudio` only divides by `max(1, 5·std)` [code `comfy_extras/nodes_audio.py:107-109`]. For music, std is about 0.1–0.2, so nothing is scaled and peaks above 0 dBFS reach the FLAC writer [inference].
5. **A free lyric-coverage scorer already exists upstream.** The paper's Attention Alignment Score (coverage, monotonicity and path confidence from DiT cross-attention with DTW) [web 2602.00744 §4.2] is implemented upstream. It reads fixed heads `{2:[6], 3:[10,11], 4:[3], 5:[8,9], 6:[8]}` [code `acestep/core/generation/handler/lyric_alignment_common.py:12`; `acestep/core/scoring/dit_score.py:117-215`]. One extra DiT forward with early exit at layer 6 scores a candidate [code `lyric_timestamp.py:70-90`]. The released DiTs are marked **RL ❌** [web README], so this alignment RL was never applied to the weights we run. That leaves room for our own reward LoRA.

## Block diagram

**Text and planning (the text encoder side)** [code `comfy/text_encoders/ace15.py`]
- **Qwen3-0.6B caption encoder** (`qwen3_06b`): 28 layers, hidden 1024 [code `comfy/text_encoders/llama.py:269-291`]. It reads `# Instruction / # Caption / # Metas` [code `ace15.py:263`]. Last hidden state goes to `text_projector` 1024→2048 [code `ace_step15.py:541, 580`].
- **Lyrics**: `# Languages\n{lang}\n\n# Lyric\n{lyrics}` is tokenized. Only the token embeddings are used (layer `[0]` = the input to block 0, no norm) [code `ace15.py:262, 346-349`; `llama.py:1069-1071`; `sd1_clip.py:279`]. This matches upstream's `embed_tokens` [code `acestep/core/generation/handler/conditioning_embed.py:79`]. No truncation in ComfyUI; upstream truncates the caption at 256 and the lyrics at 2048 tokens [code `conditioning_text.py:130-142`].
- **5 Hz LM planner**: Qwen3-1.7B, named "qwen3_2b" (hidden 2048, 28 layers) or Qwen3-4B (hidden 2560, 36 layers), with vocab 217 204 [code `llama.py:293-339`; `supported_models.py:2415-2423`].
  - It samples audio-code tokens in the ID range 151669–215669, which is 64 000 codes [code `ace15.py:98-99`].
  - It runs with CFG as a batch of 2 (positive and negative), plus temperature, top-p, top-k and min-p [code `ace15.py:31-83, 160-183`].
  - The think block is pre-filled with the user's metas (bpm, duration, keyscale, timesignature) as YAML [code `ace15.py:190-208`].

**Condition encoder**, hidden 2048, GQA with 16 query and 8 KV heads, head_dim 128 [code `ace_step15.py:1011-1068`]
- **Lyric encoder**: 8 layers, RoPE with base 1e6 [code `ace_step15.py:364-414`].
- **Timbre encoder**: 4 layers over reference latents (64-d at 25 Hz). It returns the **output at position 0 only**, so each reference contributes one 2048-d vector [code `ace_step15.py:416-502`].
- **Packing**: the cross-attention sequence is [lyrics | timbre tokens | caption], packed [code `ace_step15.py:592-593`].

**DiT**, about 1.5 B in its 24 blocks, plus about 0.8 B in the encoder, tokenizer and detokenizer, about 2.4 B in total [inference from dims; paper says "≈2B"].
- 24 blocks, hidden 2048, MLP 6144 (SwiGLU), RMSNorm with QK-norm [code `ace_step15.py:115-125, 147-249, 251-324`].
- Even-indexed layers use sliding-window self-attention (±128 tokens, about ±10 s); odd-indexed layers are global [code `ace_step15.py:224-243, 1053-1056`].
- RoPE is applied only in self-attention [code `ace_step15.py:217-219`]. Cross-attention has no AdaLN modulation and no gate [code `ace_step15.py:310-316`].
- Timestep enters through AdaLN-6 from `t` plus a mean-flow `t-r` embedding; `r=t` at inference [code `ace_step15.py:678-681, 1149-1152`].
- **Input** is 192 channels: [context source (64) | chunk mask (64) | noisy x (64)], patchified ×2 by Conv1d [code `ace_step15.py:635-639, 683-693, 1112`]. At 120 s that is 3000 frames, or 1500 tokens.

**Audio-code path**
- **Tokenizer**: attention pooling over 5-frame windows (25 Hz → 5 Hz), then ResidualFSQ with levels [8,8,8,5,5,5] = 64 000 codes and 1 quantizer [code `ace_step15.py:721-750, 821-964, 1028-1036`].
- **Detokenizer**: back to 25 Hz, 64-d. These are the "LM hints" that become the source context [code `ace_step15.py:967-1008, 1094-1108`].
- **Padding**: missing codes are filled with code 35847 [code `ace_step15.py:1099`].

**VAE**: Oobleck 1D, 48 kHz stereo, 64-d latent at 25 Hz, strides [2,4,4,6,10] = 1920×, snake activations, no tanh [code `comfy/sd.py:728-737`; `nodes_ace.py:105`; `autoencoder.py:254-271`]. About 170 M parameters, about half in the decoder [inference from channel math]. The paper says Muon-trained and adversarially fine-tuned, with KL removed in the last 100k steps [web §3.1].

## Control parameters

"Prompt-only" means the value is rendered as text into a prompt; it has no numeric embedding.

| Parameter | Type / range | Where it enters | Explicit or prompt-only |
|---|---|---|---|
| tags (caption) | string | Qwen3-0.6B `# Caption` [`ace15.py:263`]; LM `# Caption` [`ace15.py:261`] | prompt |
| lyrics, including `[Verse]` and other structure tags | string | lyric embeddings → lyric encoder [`ace15.py:262, 346-349`]; LM prompt [`ace15.py:266`] | prompt; tags are ordinary tokens with no special handling |
| bpm | int 10–300 [`nodes_ace.py:42`] | `# Metas - bpm:` [`ace15.py:210-223`] and LM think YAML [`ace15.py:190-208`] | prompt (structured text) |
| keyscale | 34 options [`nodes_ace.py:46`] | same as bpm | prompt |
| timesignature | 2/3/4/6 | same as bpm | prompt |
| duration | float 0–2000 s | metas text **and** LM code count `ceil(d)*5` [`ace15.py:243-247`] | text plus a hard length |
| language | ~50 codes plus `unknown` | `# Languages` in the lyric prompt only [`ace15.py:262`] | prompt |
| seed (TextEncode) | int | LM sampling generator [`ace15.py:118-119`] | explicit; decides structure |
| generate_audio_codes | bool | off → `is_covers=False`, silence source [`model_base.py:2706-2711`] | explicit |
| cfg_scale, temperature, top_p, top_k, min_p (LM) | floats/ints | `_sample_audio_token` [`ace15.py:31-83`] | explicit; CFG direction is metas-only (see above) |
| caption_negative, lyrics_negative, use_negative_caption, bpm_negative, duration_negative, keyscale_negative, timesignature_negative, language_negative, min_tokens, max_tokens | tokenizer kwargs | [`ace15.py:227-258`] | **hidden**: no node input. Also, `max_tokens` is ignored at the call site [`ace15.py:353`] |
| Reference audio (timbre) | latent [B,64,T] | timbre encoder and cover source together [`model_base.py:2697-2717`] | explicit but coupled to cover |
| audio_codes | list of ints 0–63999 in the conditioning dict | `get_output_from_indices` → detokenizer → source [`ace_step15.py:1097-1104`] | explicit (editable by a custom node) |
| is_covers | bool (internal) | picks LM-hint source or reference/silence source [`ace_step15.py:1107-1110`] | hidden |
| chunk_masks, src_latents | tensors | forced to ones and to x [`ace_step15.py:1121-1137`] | **not reachable** |
| null condition (CFG negative) | `ConditioningZeroOut` → `null_condition_emb` | [`model_base.py:2687-2690`; `ace_step15.py:1146-1147`] | explicit |
| DiT cfg | KSampler float | turbo is CFG-distilled, so use 1.0 [web §4.1; code upstream turbo `generate_audio` ignores CFG] | explicit |
| Guidance variant | upstream base model: APG by default, ADG optional, `cfg_interval_start/end` [code `models/base/modeling_acestep_v15_base.py:1855-1864, 2054-2072`] | ComfyUI has a generic `APG` node [code `comfy_extras/nodes_apg.py:17`]; no cfg-interval node for ACE | partly |
| shift / schedule | ModelSamplingAuraFlow, default 3 [`supported_models.py:2394-2397`] | turbo was distilled on shifts {1,2,3} only [web §4.1; code turbo `SHIFT_TIMESTEPS`] | explicit |
| Sampler | KSampler euler | upstream also has heun, an SDE mode, velocity-norm clamp, velocity EMA, and **DCW on by default** (`dcw_scaler=0.05`) [code turbo `generate_audio` params 1868-1892] | DCW, heun and the SDE mode are not in ComfyUI |
| repaint_start/end, crossfade, injection ratio, audio_cover_strength, cover_noise_strength, retake_variance | upstream only [code turbo 1868-1885, 1561-1590, 2001-2027] | none in ComfyUI | missing |
| Track name (lego/extract), complete classes | upstream instruction text [code `constants.py:128-156`] | ComfyUI hard-codes the instruction [`ace15.py:263`] | missing |

**Vocal gender, timbre and range (base note):** there is **no explicit input** for any of them [code: none of the above]. You can set them only through:
- caption words ("female", "alto", "breathy");
- the timbre-reference vector (one 2048-d token);
- **audio codes** from a guide melody (cover mode).

The codes carry the melody and rhythm skeleton at 5 Hz, so a guide track is the only route to "this melody, this range" [inference from the paper's "quantized latents preserve melody" §3.3].

## Timbre and reference-voice path

- **Data flow.** A reference latent (from `VAEEncodeAudio`, 48 kHz → [1,64,T]) goes through `embed_tokens` and 4 encoder layers. The output at position 0 becomes one timbre token, which is appended after the lyrics in the cross-attention sequence [code `ace_step15.py:484-502, 592`].
  - Several references per item are supported through `refer_audio_order_mask` (one token each) [code `ace_step15.py:453-482`]. ComfyUI passes only `refer_audio[-1]` [code `model_base.py:2702`].
- **Training was meant for this.** The paper trained timbre on voice-masked stems in 30 s loop-padded windows and claims "zero-shot timbre cloning" [web §2.3; Table 2 item 12].
- **Upstream preprocessing.** Upstream samples 3×10 s segments into 30 s [code `acestep/core/generation/handler/io_audio.py:117-165`]. ComfyUI passes the whole reference, truncated to the song length, which differs from training [code `model_base.py:2702`; inference on effect].
- **Can it replace RVC?** In principle yes: one in-model voice, no separation, no RVC artifacts [inference]. Untested on our data. In the paper it is a style and timbre prior, not a speaker-ID guarantee.
- **What to wire in ComfyUI.** A custom node or patch that:
  - stores `reference_audio_timbre_only` in the conditioning;
  - in `extra_conds`, puts it in `refer_audio` and keeps `audio_codes` (leaves `is_covers` unset, so `None` → LM hints) instead of switching to cover.

  This is about a 20-line change to `model_base.py:2697-2717`, or a model-wrapper node that rewrites `kwargs` before `extra_conds` [inference]. Shapes: [1,64,750] for a 30 s reference.
- **Getting a Sayano reference.** For a voice we only have as an RVC model, run RVC once on a clean a-cappella to make a 30 s reference, then reuse it. Note that the Sayano model has no stated licence.

## Cover, repaint and audio-code paths

- **Cover in ComfyUI (stock):**
  - Set Reference Audio: the reference is tokenized to 5 Hz FSQ codes, detokenized, and used as the source. The song keeps the reference's melody and rhythm while the text and lyrics re-render it [code `ace_step15.py:1102-1108`]. The timbre also comes from that reference.
  - `generate_audio_codes` should be off; the tooltip says so [code `nodes_ace.py:47`].
- **Codes are editable.** `audio_codes` is a plain Python list inside the conditioning [code `ace15.py:354`; `model_base.py:2708-2710`]. A small node could:
  - splice codes across sections, for example regenerate the LM over a window and stitch;
  - keep the codes and change only the lyrics, caption or KSampler seed.
- **Repaint (regenerate just the chorus):**
  - Upstream: silence the source in the region, set `chunk_mask` to 1 only there, inject the noised clean source outside the region for the first 50 % of steps, then crossfade 10 frames [code `conditioning_masks.py:46-107`; turbo `_repaint_step_injection` / `_repaint_boundary_blend` 1561-1590, 2183-2195]. Works on **turbo**.
  - ComfyUI: needs a model patch that supplies `chunk_masks`/`src_latents`, since `forward` overrides them [code `ace_step15.py:1121-1137`].
  - A stock approximation (`SetLatentNoiseMask` on a 1D latent) gives sampler-level inpainting without the model knowing the region. Whether it works on 1D audio is unverified [inference].
  - Caveat: if the LM codes have no vocals in that region, repainting with the same codes will not add the chorus. You must change the codes (plan) or use repaint without code hints [inference].

## Why lyrics get skipped

1. **Fixed code budget, lyrics too long for 120 s at 66 bpm.** See *What matters most* [code + inference].
2. **LM CFG uncond is the legacy layout** (caption and lyrics on both sides), so no lyric guidance. **The assistant turn is closed** before the codes [code `ace15.py:227-229, 261`; upstream fix `llm_inference.py:1737-1800`].
3. **Lyric-encoder attention differs from upstream.** Upstream lyric and timbre encoder layers alternate sliding (128) and full attention (`config.layer_types`: layer 0, 2, … sliding) [code `models/common/configuration_acestep_v15.py:253-256`; turbo `AceStepEncoderLayer.attention_type` 377-400, masks 630-700]. ComfyUI's encoder layers are all full attention [code `ace_step15.py:340-343`, no `sliding_window`]. Our lyrics are about 300+ tokens, so these differ [code]; the effect on quality is unmeasured [inference].
4. **The structure is set at the LM stage.** The DiT follows the code context, so reseeding KSampler will not restore a missing chorus. Reseed TextEncode instead [inference from `ace_step15.py:1104-1112`].
5. **No stochastic romanization at inference.** Training romanized 50 % of non-Roman lyrics [web §2.3]. For rare Russian words, try transliterated lyrics [inference].
6. **The v1 paper links omitted lyrics to missing semantic guidance.** It used REPA with MERT and mHuBERT [web 2506.00045 §3.1.4, §3.3.2]. The 1.5 report does not mention REPA [web].

## Clipping

The waveform comes out of `vae.decode` → `vae_decode_audio`, whose only normalization is std-based and inactive for music [code `nodes_audio.py:98-111`]. There is no tanh in the decoder [code `autoencoder.py:264`].

- **Where to put headroom:** a true-peak normalize to −1 dBTP (4× oversampled) **immediately after VAEDecodeAudio**, before the RoFormer split and before any SaveAudio.
- **On later stages,** apply the same limit after the remix or master stage [inference].

## Avoiding scatter-gather

**Doing it the way professionals do (conditioned separate tracks).** The model has this built in.

- **What it supports:**
  - lego: "Generate the {TRACK} track based on the audio context:";
  - extract;
  - complete;
  - the source latent is kept un-silenced for lego [code `conditioning_masks.py:85-91`; `constants.py:128-156`];
  - track names: woodwinds, brass, fx, synth, strings, percussion, keyboard, guitar, bass, drums, backing_vocals, vocals;
  - paper backing: §3.3 omni-task; the curriculum added 6 M stem-separated tracks [web].
- **Proposed pipeline:**
  1. turbo text2music, instrumental (piano backing), with codes;
  2. **base** lego `VOCALS` with lyrics, the backing as source, and a timbre reference;
  3. sum the two latents' decoded audio.

  No separation and no RVC.
- **Caveats:**
  - Lego is base-only (README quality "Medium" or "High" for xl-base) [web].
  - The lego output being a clean vocal stem rather than a mix is [inference]; this needs a spike.
  - Base at 50 steps with CFG ≈ 100 forwards. At our 0.3–0.5 s per forward that is roughly 30–50 s per song on the 3090 [inference].
- **What ComfyUI exposes:** none of it. Needed:
  - an instruction-aware TextEncode (the template is hard-coded at `ace15.py:263`);
  - a model patch for `src_latents`, `chunk_masks`, `is_covers=False`, and a separate timbre reference.

  Estimate 150–250 lines [inference]. The cheaper route: run upstream ACE-Step-1.5 (its CLI or API server supports `task_type="lego"`, `reference_audio`, and repaint) on the shard, and keep ComfyUI for the rest.
- **Reverse variant:** guide melody first, then complete. For example, a sung or MIDI guide becomes cover codes, which control melody and range, then the `complete` task builds the accompaniment.

**Losses at sampling time (DPS / universal guidance).**
- **Is the VAE decoder differentiable?** Yes: plain convolutions plus snake activations [code `autoencoder.py:143-250`].
- **Memory.** Full 120 s backward is about 15–20 GB of activations (the highest-resolution block is 128 ch × 5.76 M samples) [inference]. Feasible only with windowed decode (5–10 s) and checkpointing, at roughly 1–2 GB.
- **Cost.** Each guided step is a DiT forward, a windowed decode, the loss model, and a backward through the VAE and DiT: about 4–6× a plain step. That is roughly 15–30 s per song on turbo [inference].
- **Why it is a poor fit:**
  1. Turbo is an 8-step DMD/adversarial student [web §4.1], and gradient guidance on few-step students is unreliable.
  2. The skipped chorus is decided by the **codes context**, which gradients on x will not rewrite [inference].
  3. A peak penalty is better done as post-normalization.
  4. Speaker similarity is better served by the timbre token.
- **Better per-loss routes:**
  - Lyric coverage: **AAS on cross-attention**, no VAE needed. Use it for best-of-N reranking first; the paper endorses "re-ranking of candidate batches using intrinsic rewards" [web §4.1].
  - A differentiable soft-coverage on those heads could also serve as a latent-space guidance term without any decode [inference].

**Reward fine-tune.**
- **Method.** The paper itself uses DiffusionNTF on the DiT with AAS as the reward, and GRPO on the LM [web §4.2]. The released DiTs are not RL'd [web README].
- **Our version.** A LoRA on the DiT (2B bf16 with gradient checkpointing fits 24 GB [inference]), trained with:
  - AAS coverage plus a Whisper-CTC check as the reward;
  - DiffusionNTF or DPO-style on our own generations, so no backprop through the sampler.
- **Rough cost** [inference]: about 1–2 k generations (2–4 s each, ≈1–2 h), plus a few hours of training on the 3090.
- **Upside and limit.** DiT-side coverage improves, but LM planning still decides the structure. For the LM, best-of-N seeds or the CFG fix are cheaper than RL.

## "Add a head" options, ranked by value for cost (24 GB)

1. **AAS lyric-coverage scorer** (zero training).
   - Reads: cross-attention probabilities of layers 2–6 at the listed heads, lyric-token rows only, from one DiT pass at `t = 1/steps` on the final latent [code upstream `lyric_timestamp.py:70-90`; `lyric_alignment_common.py:12`].
   - Use it for best-of-N seeds and to flag skipped lines.
   - Cost: a ComfyUI attention patch plus about 200 lines ported from `dit_score.py`/`_dtw.py`.
2. **Timbre-only reference wiring**, then an **optimized timbre token**.
   - The timbre condition is a single 2048-d vector [code `ace_step15.py:500`], so textual-inversion-style tuning of that vector (2048 parameters) with the flow-matching loss on 1–5 min of the target voice is cheap (minutes) [inference].
   - Data: a-cappella or mixes of the target voice with lyrics.
3. **Lego/repaint custom node** (no training; unlocks one-pass vocal-over-backing and section regeneration).
4. **DiT LoRA**, either style/voice from a few songs (upstream `train.py`/`training_v2`; the paper says "a LoRA from just a few songs") [web abstract], or the reward LoRA above.
5. **Learned coverage head** (a small MLP or conv over the AAS head maps → per-line sung or missed).
   - Labels come automatically from Whisper forced alignment on our generations.
   - Only worth it if raw AAS correlates poorly with Whisper on our songs.
6. **Quality/artifact classifier on latents** (64×T → clipping or harshness score). Low value, because a decode costs only about 1 s [inference].

## Paper vs implementation

| Item | Paper / upstream | ComfyUI | Lesson |
|---|---|---|---|
| LM CFG uncond | `NO USER INPUT`; caption and lyrics amplified [code upstream] | legacy (metas-only direction) | port the fix |
| Assistant turn before codes | open [code upstream] | closed with `<|im_end|>` | port the fix |
| Encoder sliding window | alternating in lyric and timbre encoders [code upstream] | all full attention | possible mismatch; A/B a patch |
| Timbre reference | separate from source; 3×10 s = 30 s [code upstream; web §2.3] | coupled to cover, full length | decouple |
| Tasks | 6–7 tasks via source and mask [web §3.3; code upstream] | text2music and cover only | custom node or run upstream |
| Sampler extras | DCW on by default, heun, SDE, velocity clamp/EMA, `audio_cover_strength`, `cover_noise_strength`, retake variance [code upstream turbo] | none | try DCW first (cheap, default upstream) |
| Guidance (base/SFT) | APG default, cfg interval [code upstream base] | plain CFG; generic APG node exists | use the APG node with base/SFT |
| CoT | LM writes metas, caption, language and structure [web §3.4] | user metas pre-filled; no LM rewrite | could let the LM plan a duration that fits the lyrics |
| AAS / intrinsic RL | described [web §4.2]; scorer in code; released DiT not RL'd [web README] | none | the reranking and LoRA opportunity |
| Test-time scaling | re-rank candidate batches [web §4.1] | none | best-of-N |
| v1: REPA (MERT + mHuBERT), speaker encoder (10 s a-cappella, dropout 50 %, removed in final FT) | [web 2506.00045 §3.1.4, §3.2, §3.3.2] | n/a | an mHuBERT-alignment auxiliary loss is a proven anti-omission trick for a LoRA |
| v1: lyric2vocal LoRA, StemGen ControlNet, singing2accompaniment | [web §6.2] | n/a | this "separate conditioned track" idea became 1.5's lego and complete |
| Layer indexing | "odd layers sliding" | index 0, 2, … sliding | same thing (1-based vs 0-based) |

## Other wins in the code

- **TextEncode is the slowest step** (about 600 codes × CFG batch of 2). ComfyUI caches its output, so iterate on the DiT seed or sampler without re-running the LM. Try the 4B LM (README: "Strong" composition) on the 3090 for lyric adherence; expect about 2× the LM time [web; inference].
- **Two seeds:** the LM seed sets structure and lyric placement; the KSampler seed sets rendering.
- **DCW** (wavelet correction, on by default upstream) is a cheap port for clarity [code].
- **Best model per step.** Keep ACE for generation. If lego vocals work, separation and RVC drop out entirely. If not, separation is still needed, and timbre-token or reference voice is the first thing to test against RVC.
- **Russian lyrics:** test romanized input for rare words.

## Written to disk

- **Web sources**, via `save_source.py` under `/home/newub/w/vamp-interface/docs/research/sources/2026-12-20-music-pipeline-arch/web/`, each with raw, text and card plus a `fetch-log.jsonl` entry, all HTTP 200:
  - `arxiv-2602.00744-ace-step-1.5-pdf`
  - `arxiv-2602.00744-abs`
  - `arxiv-2506.00045-ace-step-v1-pdf`
  - `arxiv-2506.00045-abs`
- **Upstream clone:** `/home/newub/w/vamp-interface/docs/research/sources/2026-12-20-music-pipeline-arch/repos/ACE-Step-1.5/`, shallow, commit `2e59c9d00d62c86ddb3d3b779203a20663f001f7`.
- Nothing else was written, no scratch scripts, and no GPU jobs were run.
