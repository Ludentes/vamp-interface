# Review: ACE-Step 1.5 cover-control node, tests, driver (2026-12-20)

Scope: `comfyui/custom_nodes/ace_cover_control/{cover_core.py,__init__.py}` (identical to the live copy in
`~/w/ComfyUI/custom_nodes/ace_cover_control/`, checked with `diff -r`), `tests/ace_cover/test_cover_core.py`
(26 pass), `exp_output/ace_cover/scripts/{run_cover.py,render_guides.py}`. Checked against ComfyUI source
(`comfy/ldm/ace/ace_step15.py`, `comfy/model_base.py`, `comfy/samplers.py`, `comfy/model_patcher.py`,
`comfy/model_management.py`, `comfy_extras/nodes_ace.py`, `nodes_audio.py`, `nodes.py`) and upstream
ACE-Step-1.5 @ 2e59c9d. No ComfyUI server or GPU job was touched; all probes are CPU and model-free.

## Verdict

The core mechanism is sound for the configuration the driver actually runs (batch 1, cfg 1.0, euler, simple
scheduler, shift 3, 8 steps). No high-severity bug on that path. The patch is reached by `forward`, the sigma
scale matches `sample_sigmas`, the step-to-cover mapping equals upstream `int(num_steps*strength)` including after
`KSamplerAdvanced start_at_step`, the 750-frame timbre is valid against any noise length, and the object patch
does not leak into other clones. Findings below are latent bugs (batch > 1, multi-eval samplers), driver
bookkeeping bugs that can silently mislabel takes, and parity gaps.

## Answers to the specific questions

**Is the object patch applied and reached?** Yes. `ModelPatcher.patch_model` (model_patcher.py:1138-1141) calls
`comfy.utils.set_attr(self.model, "diffusion_model.prepare_condition", fn)`, which is a plain `setattr` on the
`AceStepConditionGenerationModel` instance (utils.py:999-1006). `forward` calls `self.prepare_condition(...)`
(ace_step15.py:1141-1146), and an instance attribute shadows the class method, so the unbound closure is called
with exactly the positional args it declares. Proven model-free in `repro_forward_reaches_patch.py`, which runs
ComfyUI's real `forward` source on a stub `self`: the patch is reached, the decoder gets `[guide hints | chunk
mask]`, the encoder gets our `[1,750,64]` timbre and not `refer_audio`.

**Leak into other clones?** No. `object_patches_backup` is the same dict object across all clones
(`get_clone_model_override`, model_patcher.py:433, used in `clone` at :463). Loading any clone goes through
`partially_load` (model_patcher.py:1279-1288 and the dynamic variant 2245-2251), which first calls
`unpatch_model(unpatch_weights=False)`; that restores every backed-up key (:1188-1192), ours included, before the
new clone applies its own object patches. `load_models_gpu` detaching our clone with `unpatch_all=False`
(model_management.py:958-962) therefore does not leave the patch behind. The wrapper lives in the clone's
`model_options` (deep-copied per clone), so it does not leak either.

**Sigma scale in `model_function_wrapper`.** Same scale. `calc_cond_batch` passes `timestep_` = the raw sigma
(samplers.py:333/524); `sample_sigmas` is the sigma tensor the sampler runs over (samplers.py:1229). The
model's own `timestep()` conversion happens later, inside `_apply_model` (model_base.py:233). With
`KSamplerAdvanced(start_at_step=k)`, `sigmas = sigmas[k:]` (samplers.py:1453-1455) before 1229, so
`sample_sigmas` is the truncated schedule, `n = len-1` is the remaining step count, and `cover_steps(n, s)` equals
upstream's recount `int(len(t_schedule)*s)` after truncation (turbo.py:2066-2091). ComfyUI's
shift-3/8-step simple schedule `[1, .9545, .9, .8333, .75, .6429, .5, .3, 0]` equals upstream
`SHIFT_TIMESTEPS[3.0]` (turbo.py:1929). Checked in `repro_step_mapping.py` (parts 1-2).

**Timbre shape vs noise length.** Fine. `AceStepTimbreEncoder.forward` (ace_step15.py:~490-505) runs the layers
over the reference and keeps only token 0 (`hidden_states[:, 0, :]`), so the reference length is independent of
the noise length. `[B,750,64]` packed is what upstream feeds (io_audio.py:117-170, conditioning_embed.py:47).

**Dtype / device / lowvram.** No problem found. `_apply_model` converts every extra cond to the inference dtype
and device (model_base.py:237-248), so `text_hidden_states`, `refer_audio` and `src_latents` agree. Calling
`dm.tokenizer`, `dm.detokenizer` and `dm.encoder` directly is what stock `prepare_condition` already does: the
same `operations` layers with on-the-fly weight casting, and `get_output_from_indices` casts its codebook
through `cast_to` (ace_step15.py:873-884). ACE 1.5 has no `get_writable_model` override, so no substitute model
appears during sampling.

**CFG batching.** With cfg 1.0 the uncond pass is skipped. With cfg > 1, the `ConditioningZeroOut` negative gets
`replace_with_null_embeds` as a `CONDConstant` (model_base.py:2688-2690), so cond and uncond have different keys
and are never concatenated: each call is B=1 and gets the guide hints, which matches upstream (context latents
are shared, only the encoder states are nulled). Batch > 1 from the latent is broken; see the first finding.

## Findings, by severity

### MEDIUM: batch > 1 routes every timbre to item 0, and items 1..B-1 get no timbre token
- `cover_core.py:137`: `order = torch.zeros((b,), device=device, dtype=torch.long)`
- ComfyUI `unpack_timbre_embeddings` (ace_step15.py:~455-480) groups references by `refer_audio_order_mask`. With
  all zeros, item 0 receives B (identical) timbre vectors and items 1..B-1 get mask 0. `pack_sequences` then
  drops them, so those items have no timbre token at all. Upstream uses the batch index
  (conditioning_embed.py:49/65 `refer_audio_order_mask.append(batch_idx)`).
- Stock ComfyUI has the same bug (`forward` builds zeros, ace_step15.py:1131-1132), but the node owns
  `prepare_condition` and can fix it locally.
- `tests/ace_cover/test_cover_core.py:161` asserts `torch.all(order == 0)` for b=2, so the test locks the bug in.
- Repro: `repro_order_mask.py` (output: zeros give mask `[[1,1],[0,0]]`; arange gives `[[1],[1]]`).
- Not hit by the driver (batch_size 1, cfg 1.0).
- Fix: `order = torch.arange(b, device=device, dtype=torch.long)`. Change the test to expect `[0, 1]`.

### MEDIUM: run_cover records the wrong audio file when an output already exists
- `run_cover.py:190`: `"audio": str(ARCH / "audio/takes" / f"{tag}_00001.flac")` is assumed, not read back.
  `SaveAudio` picks the next free counter. Two cases mislabel a take: rerunning a tag after deleting its JSON,
  and a run that saved audio but failed before the JSON was written (status != success → `sys.exit(1)`
  before `.json`). In both, the new take is `_00002` while the JSON and the jsonl log point at the stale
  `_00001`, and the measurement harness then scores the wrong audio.
- Fix: take the path from history: `o = hist["outputs"]["8"]["audio"][0]`, then
  `ARCH/"audio"/o["subfolder"]/o["filename"]`. Assert it exists.

### MEDIUM: sweep tags collide (timbre_crop and reference directory are not in the tag)
- `run_cover.py:148-157`: the tag has no `timbre_crop`. The reference is identified by
  `Path(...).stem.replace("_00001","")` only. Since `run_cover.py:183-185` skips an existing tag, a
  `--timbre-crop first_30s` arm after a `3x10s` arm silently does nothing. Two references with the same file
  name in different folders also collide.
- `stage_input` (`run_cover.py:59-65`) has the matching problem on the input side: it copies to
  `input/ace_cover/<name>` and refreshes only if the source is newer. With two different sources of the same
  name, whichever was staged last wins, and the older one is never re-copied.
- Repro: `repro_tag_collision.py`.
- Fix: add `_tc-{crop}` when the mode is node and the timbre mode is not none. Use a short hash of the
  resolved reference path in the tag, and stage under a hash-prefixed name.

### LOW-MEDIUM: `timbre_mode="guide"` is not stock behaviour, so it is a weak leak control
- `__init__.py:208-210` says "guide = the guide itself (stock behaviour, for leak tests)". Stock feeds the
  timbre encoder the full noise-length guide, padded with silence (model_base.py:2697-2715). The node feeds a
  3x10 s crop (or `first_30s`). The timbre encoder attends over the whole reference before keeping token 0, so
  the two inputs differ.
- Fix: either rename the help text to "guide as timbre (3x10 s crop)", or add a crop mode `"full"` that pads or
  crops to the noise length. For the leak baseline, use the driver's `--mode stock`.

### LOW: heun and other multi-eval samplers switch condition mid-step
- `cover_core.py:40-55` maps a call to the nearest schedule sigma. k-diffusion heun evaluates its corrector at
  `sigmas[i+1]` (k_diffusion/sampling.py:296), which maps to step i+1. So for the last cover step, the predictor
  runs with the cover condition and the corrector without it. Upstream switches only between steps
  (turbo.py:2091), heun mode included. dpm_2-style midpoints can do the same.
- Repro: `repro_step_mapping.py` part 3 (strength 0.5: step 3 is mixed).
- The driver uses euler, so it is unaffected.
- Fix: map sigma to the step whose interval contains it: `idx = count(s[:-1] > sigma + eps)`, with
  `idx = max(idx-1, 0)` when the sigma is not an exact node. That gives step i for any σ in (σ_{i+1}, σ_i].
  Alternatively, read the step from `transformer_options` if a sampler wrapper is added.

### LOW: `noise_start_step` breaks ties differently from upstream
- `cover_core.py:58-64` runs argmin over ComfyUI's float32 sigmas. At c=0.6, 1-c=0.4 is equidistant from 0.5
  and 0.3. Upstream (`min` over python floats, turbo.py:2054) picks index 6. Core picks 7, because 0.3 in
  float32 is 0.30000001. The driver's own float64 copy (`run_cover.py:68-73`) agrees with upstream, so the
  driver is right and the core helper is the outlier. Nothing in the node calls it today.
- Repro: `repro_step_mapping.py` part 4.
- Fix: compute the distance in float64 from rounded sigmas (`round(float(s), 6)`), or drop the core helper and
  keep one shared implementation that both the driver and the tests import.
- Coverage gap: no test pins the driver's copy to core's.

### LOW: guide padding uses silence from position t onward; upstream pads from the silence head
- `cover_core.py:73` uses `filler[..., t:length]`. Upstream tokenize pads with `silence_latent[:1, :pad_len]`
  (turbo.py:1630), i.e. starting at the head. ComfyUI's silence has a 4-frame non-stationary head
  (ace_step15.py:10-68). Only the last 5 Hz token is affected, and only when the guide is shorter than the
  noise by < 5 frames. When the guide is much shorter, the node pads the whole tail with silence, which upstream
  never does because cover length = source length.
- Fix (optional): for the remainder pad, use `filler[..., :pad]`. Or document it.

### LOW: the patch silently discards LM codes and a wired ReferenceTimbreAudio
- `cover_core.py:130-146` ignores `audio_codes`, `precomputed_lm_hints_25Hz`, `is_covers` and `refer_audio`. If a
  user leaves `generate_audio_codes=True` or also wires "Set Reference Audio", the LM plan or the reference is
  dropped with no message.
- Fix: log a warning once when `audio_codes is not None`, or when `refer_audio` is not the silence latent.

### LOW: `dm` is captured at patch time
- `__init__.py:232-234` closes over the module returned by `get_model_object` at patch time. A clone built with
  `clone(disable_dynamic=True)` / `get_non_dynamic_delegate` (samplers.py:1202-1203, used when conds carry hooks)
  or a multigpu deep copy has a different module object. It keeps the copied object patch, but the closure
  still calls the original module's encoder, tokenizer and detokenizer, which can sit on another device or
  hold other weights.
- Fix: in the wrapper, set `state.dm = apply_model.__self__.diffusion_model` per call, and have
  `prepare_condition` use `state.dm`.

### LOW: a downstream `set_model_unet_function_wrapper` disables cover_strength
- If any later node sets its own wrapper without chaining ours, `state.cover` stays at its last value. That is
  True on a fresh state, so strength is ignored without any message.
- Fix: also derive the step inside `prepare_condition`. `transformer_options` is not passed to it, but the
  wrapper could stash `sample_sigmas` and sigma on `state` and `prepare_condition` could assert they were
  refreshed for this call. At minimum, write `state.log` with (sigma, flag) and dump it to the run log so a
  dead wrapper shows up.

### LOW: minor robustness items
- `cover_core.py:86`: a zero-length reference gives `ZeroDivisionError`. Upstream returns None for a silent
  reference (io_audio.py `is_silence`).
- `state.log` grows forever while the node output stays cached. Use a bounded deque, or reset it when the
  step index is 0.
- `run_cover.py:136-137`: a `/prompt` validation error raises `HTTPError` without printing the response body.
  Catch it and print `e.read()`.
- `render_guides.py:36-39`: a repeated `note_on` for a pitch that is still sounding overwrites the onset and
  drops the earlier note. `chord_pitches` mis-spells sus2/sus4 (as a major third), m7b5 (perfect fifth) and aug.
  `next((build/"final").glob("*.flac"))` takes an arbitrary file if there are several. `notes[0]` fails on an
  empty MIDI.

### OPEN (parity, not introduced by the node): chunk-mask value
- ComfyUI uses `chunk_masks = ones_like(x)` (ace_step15.py:1137-1138). Upstream's default
  `chunk_mask_mode="auto"` writes 2.0 into the mask (conditioning_masks.py:74-77; default "auto" in
  generate_music.py:236). The turbo model's own self-test uses ones (turbo.py:2265). This is channels 64-127 of
  the context in both cover and non-cover phases. It is worth one A/B take (1.0 vs 2.0) before attributing
  cover quality gaps to the node. The node could expose it as a parameter.

## Driver workflow check (ComfyUI API)
All class names and input names match the sources: `CheckpointLoaderSimple`, `TextEncodeAceStepAudio1.5` (tags,
lyrics, seed, bpm, duration, timesignature as a string combo, language, keyscale, generate_audio_codes, cfg_scale,
temperature, top_p, top_k, min_p), `ConditioningZeroOut`, `EmptyAceStep1.5LatentAudio` (seconds, batch_size),
`ModelSamplingAuraFlow` (model, shift), `LoadAudio` (audio), `VAEEncodeAudio`/`VAEDecodeAudio`, `SaveAudio`
(audio, filename_prefix), `ReferenceTimbreAudio` (conditioning, latent), `KSampler`, `KSamplerAdvanced`
(add_noise, noise_seed, start_at_step, end_at_step, return_with_leftover_noise). Other checks:
- The ACE 1.5 latent format has no scale, so `process_latent_in` on the guide latent is the identity and the
  KSamplerAdvanced renoise `σ·noise + (1-σ)·guide` equals upstream `renoise`.
- The driver's `noise_start_step` agrees with ComfyUI's actual simple/AuraFlow sigmas for every c on a 0.005
  grid except the tie at c=0.6, where the driver matches upstream.
- The server on :8201 runs with `--output-directory exp_output/ace_cover/audio --cache-none`, so the
  `audio/takes/` path convention holds (but see the `_00001` finding).

## Test coverage gaps
- The b=2 order-mask test asserts the buggy value (line 161).
- No test runs ComfyUI's real `forward` source against the patch. `repro_forward_reaches_patch.py` does this
  model-free and could be promoted into the suite.
- Nothing tests the driver: noise_start_step parity with core, tag uniqueness across all sweep axes, or the
  workflow's node and input names. A test could load the class names from `nodes.py` and `comfy_extras`
  without starting a server.
- No test for multi-eval samplers (heun) or for the tie-break.
- Timbre edge cases are untested: an exact 750-frame reference, 750 < T < 1000 with 3x10s, and T = 0.
- No dtype test (e.g. bf16 inputs, to check that hints and context come out in `src_latents.dtype`).
- No end-to-end check that the run log shows the cover/non-cover sequence. Recommend logging `state.log` per
  run (expected: `[True]*int(n*s) + [False]*rest` for cfg 1) and checking it in the first smoke take.

## Files written
- `exp_output/ace_cover/review/review-node.md` (this report)
- `exp_output/ace_cover/review/progress.md` (milestones)
- `exp_output/ace_cover/review/repro_order_mask.py` (reproduces the batch>1 timbre bug)
- `exp_output/ace_cover/review/repro_step_mapping.py` (schedule parity, truncated-schedule counts, heun mixing,
  tie-break)
- `exp_output/ace_cover/review/repro_tag_collision.py` (reproduces the tag collision)
- `exp_output/ace_cover/review/repro_forward_reaches_patch.py` (positive check: real `forward` reaches the
  patch)

Run any probe with: `uv run --no-project --with torch python exp_output/ace_cover/review/<file>.py`
