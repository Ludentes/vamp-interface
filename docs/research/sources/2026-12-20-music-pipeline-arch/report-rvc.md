# RVC in TTS-Audio-Suite: architecture review, artifact sources, and paper vs implementation

Code root (`R` below): `/home/newub/w/vamp-interface/docs/research/sources/2026-12-20-music-post-nodes/repos/diodiogod__TTS-Audio-Suite`. Paper archive (`W` below): `/home/newub/w/vamp-interface/docs/research/sources/2026-12-20-music-pipeline-arch/web`. Tags: [code] means read in this tree, [web] means read in a saved source, [inference] means my reasoning and not yet measured. I only read code and papers; no GPU jobs ran.

## Headline findings

Four of these are real bugs or deviations from upstream RVC. Each one plausibly adds to the clicks and the harshness, and each is cheap to test.

1. **The coarse pitch embedding is fed on the wrong scale.** Training maps f0 into 256 bins using f0_max = 1100 Hz (`R/engines/rvc/impl/pitch_extraction.py:406-407`; the bundled training also uses this default, `R/engines/rvc/training/dataset.py:495`). Upstream also uses 1100 (`W/text/rvc-upstream-pipeline-main.txt:74-77`). Inference here calls `pipeline(..., f0_min=50, f0_max=1600)` (`R/engines/rvc/impl/vc_infer_pipeline.py:176`). `vc_single` never overrides that (`:448-468`), and the value reaches the bin mapping (`pitch_extraction.py:449-452`). [code]
   - Computed effect: the coarse pitch input to `enc_p` (`R/engines/rvc/impl/lib/infer_pack/models.py:86,98`) says the note is lower than it is. The error is 2.5 semitones at 110 Hz, 4.4 at 440 Hz and 5.4 at 880 Hz.
   - The continuous f0 that drives the NSF sine source is still correct.
   - So the prior is conditioned on one pitch while the excitation carries another. That plausibly causes timbre and formant inconsistency, which would sound buzzy or harsh on high sung notes. [inference]
2. **HuBERT/ContentVec features come from layer 11, not layer 12.** The code takes `hidden_states[output_layer-1]` (`R/engines/rvc/impl/lib/infer_pack/loaders.py:205`, also `:133`). In HF Transformers, `hidden_states[N]` is the output after N layers. Upstream RVC, now also HF-based, documents that `hidden_states[N]` equals fairseq `output_layer=N`, and it uses `last_hidden_state` for v2 and `hidden_states[9]` for v1 (`W/text/rvc-upstream-hubert-main.txt:71-73,91,115`). [code+web]
   - Sayano.pth was trained upstream on layer-12 features, so every frame it sees here is off-distribution. [inference]
   - Models trained with the bundled trainer use the same off-by-one, so they are self-consistent (`dataset.py:485-487`). [code]
3. **Index retrieval uses k=1 instead of upstream's k=8.** The code calls `index.search(npy, k=1)` (`vc_infer_pipeline.py:104`); upstream uses `k=8` with inverse-square-distance weighting (`W/text/rvc-upstream-pipeline-main.txt:186`). [code+web]
   - With k=1 the weighting does nothing, so at index_rate 0.75, 75% of each 20 ms frame is snapped to one training frame. Adjacent frames can snap to unrelated frames, and the decoder renders those discontinuities as transients and a "grainy/metallic" texture. [inference]
   - The index is IVF with nprobe=1 (`R/engines/rvc/training/index_builder.py:105-108`), so the single neighbour is also approximate. [code]
4. **Output is always peak-normalised to 0.99.** `audio_max = max/0.99; audio_opt*MAX_INT16/audio_max` (`vc_infer_pipeline.py:292-293`). Upstream only scales down when the peak is over 0.99 (`rvc-upstream-pipeline-main.txt:402-405`). This explains the measured −0.09 dBFS peaks, and it boosts quiet takes. [code+web]

Other facts about our current setup:

- **Our A/B workflow does not use 30 s chunks.** `build_rvc_ab.py` sets `enable_custom_chunking: False`, so `max_chunk_duration=30` is ignored (`R/nodes/unified/voice_changer_node.py:268-290`). RVC's native segmentation applies instead (next section). [code]
- **`filter_radius` does nothing for rmvpe, fcpe or crepe.** It only median-filters `harvest` (`pitch_extraction.py:426-428`). Upstream is the same. [code]
- **mangio-crepe has no unvoiced detection.** `torchcrepe.predict` is called without periodicity (`pitch_extraction.py:121-143`), so nearly every frame gets a pitch. As a result `protect` is inert, and the NSF puts a sine under breaths and sibilants. That is a confound in the S3crepe arm. [code + inference]
- **The fcpe arm may secretly be rmvpe.** If torchfcpe is missing or throws, `fcpe` silently falls back to RMVPE (`pitch_extraction.py:340-346`). Check the S2fcpe log for "falling back to RMVPE". [code]
- **RMVPE's voicing threshold is far below the paper's.** The code uses `thred=0.03` (`pitch_extraction.py:249`); the paper's default is 0.5 (`W/text/rvc-upstream-pipeline-main.txt:106` matches the code; the paper value is in `W/text/rmvpe-2306.15412.txt:107-122`). Breath, reverb tails and sibilant edges get voiced, which leads to more voiced/unvoiced flips (see clicks). [code+web+inference]

## How inference works, step by step

All citations are [code].

1. **Input to mono at 16 kHz.**
   - The voice changer averages channels (`voice_changer_node.py:430-434`), and `remix_audio` resamples with torchaudio to 16 kHz (`R/engines/rvc/impl/lib/audio.py:170-198`, called from `vc_infer_pipeline.py:425-426`).
   - A 5th-order Butterworth 48 Hz high-pass is applied with filtfilt (`vc_infer_pipeline.py:26,181`).
2. **Segmentation.** It only kicks in when the padded audio is longer than `t_max`.
   - On the 3090 in fp16: x_pad = 3 s, x_query = 10 s, x_center = 60 s, x_max = 64 s (`R/engines/rvc/impl/config.py:128-133`).
   - Cuts fall every ~60 s, at the quietest point within ±10 s (`vc_infer_pipeline.py:185-193`).
   - Each segment gets 3 s of reflect-padded context on each side (`:199,237-262`). The output is trimmed by `t_pad_tgt` minus one target frame per side, which is the suite's own patch (`:29-51`). So each joint keeps about 10 ms of duplicated audio, with no crossfade.
   - The joints sit at quiet points, which fits the finding that chunk boundaries have no clicks.
3. **f0 extraction.** It runs once over the whole padded audio (`:212-232`).
   - `get_f0`: method, then optional autotune, then the semitone shift, then the optional `f0_file` override, then 256 mel-spaced coarse bins (`pitch_extraction.py:394-454`).
   - RMVPE decodes by argmax plus a local weighted average over 9 bins, with threshold 0.03 and no temporal smoothing (`R/engines/rvc/impl/lib/rmvpe.py:672-747`).
4. **Content features.**
   - ContentVec (v2) produces 768-d features at 50 Hz (`vc_infer_pipeline.py:79-84`; for the layer used, see headline finding 2).
5. **Index blend.**
   - k=1 search, then `feats = idx*rate + feats*(1-rate)` (`:98-133`).
6. **Frame-rate doubling.**
   - Nearest-neighbour upsampling to 100 Hz (`:135-139`), which is the same as upstream.
7. **Protect.**
   - The per-frame mask is 1 where f0 > 0 and `protect` elsewhere, a hard binary switch. Unvoiced frames get `protect*indexed + (1-protect)*raw` (`:147-153`).
   - Protect only acts on the content features. The NSF source still switches on its own.
8. **Synthesizer: VITS-style, v2, 768-d input.** `SynthesizerTrnMs768NSFsid.infer` (`models.py:829-840`):
   - The prior is `enc_p(phone + emb_pitch(coarse))`. It samples `z_p = m + exp(logs)*randn*0.66666` with no seed (`:832`), so output is non-deterministic run to run.
   - The flow is reversed, then the NSF-HiFi-GAN decoder runs.
   - Sample rate is read from `cpt["config"][-1]` (`vc_infer_pipeline.py:305`). Sayano ships `Sayano_v2_40k.index` (`R/engines/rvc/impl/rvc_downloader.py:61-70`), so the model is v2 at 40 kHz [code+inference].
   - The 40k config: upsample rates [10,10,2,2] (hop 400), 125 mels, `mel_fmax` null (`R/engines/rvc/impl/configs/40k.json`).
   - The whole `net_g` runs in fp16 on the 3090 (`vc_infer_pipeline.py:342-343`; `config.py:29`).
9. **NSF source.** `SineGen` with `harmonic_num=0`, so the fundamental only (`models.py:521`).
   - Voiced: sine amplitude 0.1 plus noise std 0.003. Unvoiced: noise std 0.1/3.
   - U/V is decided per 10 ms frame and upsampled with nearest, so there is no crossfade (`:384-441`).
   - The source is injected into every upsampling stage through `noise_convs` (`:543-555,583-584`), and the output ends in `tanh` (`:594`).
10. **RMS mix.**
    - Uses 1 s windows with a 0.5 s hop. Output is multiplied by `rms_in^(1-r) * rms_out^(r-1)` (`R/engines/rvc/impl/lib/model_utils.py:247-283`).
    - This is too coarse to cause clicks, and it has no spectral effect.
11. **Resample and normalise.**
    - `librosa.resample` from 40k to 44.1k (`vc_infer_pipeline.py:289-290`), then the forced peak normalisation (headline finding 4).

### Where the clicks plausibly come from

Ranked [inference], all from the code above:

1. **Hard voiced/unvoiced switches at three places at once.** The NSF source flips between a 0.1 sine and 0.033 noise (`models.py:436-441`). The protect mask flips the features (`vc_infer_pipeline.py:149-152`). The coarse pitch jumps to bin 1. RMVPE's 0.03 threshold creates many short voiced islands, and separation residue and clicks in the input are classified voiced. A 3× increase over the input fits "each input glitch becomes a U/V flip".
2. **Unsmoothed f0 spikes and octave jumps.** No median filter is applied for rmvpe (`pitch_extraction.py:426`). The phase stays continuous, but the instantaneous-frequency jumps become chirps and ticks.
3. **k=1 feature snapping** between unrelated training frames (headline finding 3).
4. **Unseeded prior sampling at 0.667** (`models.py:832`). This adds frame-level randomness but probably isn't the main cause.
5. **Segment joints and padding** are unlikely to be the cause: there is one joint per ~60 s and it sits at a quiet point.

### Where the 2–6 kHz harshness plausibly comes from

Ranked [inference]:

1. **Target timbre.** Sayano is a bright anime-style voice. Some of the +5 dB may simply be the conversion working as intended. To separate this, compare against another model, or against Sayano's own training audio, before treating it as an artifact.
2. **Conditioning mismatches:** wrong coarse pitch (+2.5 to 5.9 semitones), layer-11 features, and k=1 retrieval of spoken-speech frames under sung vowels. These are out-of-distribution inputs, and the GAN decoder tends to fill such regions with buzz.
3. **Sibilants and breaths getting a sine excitation** because the voicing threshold is low (or, with crepe, voicing is never off). This gives a buzzy "s".
4. **Vocoder aliasing.** HiFi-GAN-style leaky-ReLU and transposed convolutions without anti-aliasing produce inharmonic aliasing on high-f0 singing. This is the problem BigVGAN targets.
5. **The 40k to 44.1k resample** is unlikely to matter: librosa's default soxr_hq is clean, and the effect would sit above 18 kHz, not at 2–6 kHz.

## Inference knobs in the code that the nodes don't expose

| Knob | Location [code] | Worth exposing or fixing? |
|---|---|---|
| f0_min / f0_max for the coarse bins | `vc_infer_pipeline.py:176` | **Fix to 50/1100.** This is a bug, not a knob. |
| HuBERT layer | `loaders.py:205` | **Fix to `hidden_states[output_layer]`** for community models. |
| Index k (and nprobe) | `vc_infer_pipeline.py:104`; `index_builder.py:108` | **Set k=8** as upstream does; nprobe could go up to 4–8. |
| RMVPE voicing threshold | `pitch_extraction.py:249` | **Yes.** Sweep 0.03, 0.1, 0.3, 0.5. |
| f0 median, octave fix, min-voiced-run smoothing for all methods | `pitch_extraction.py:426-428` (harvest only) | **Yes.** |
| External f0 curve (`f0_file`, "time,f0" lines) | `vc_infer_pipeline.py:202-207`; `pitch_extraction.py:436-446` | **Yes.** It is the hook for a pre-cleaned f0, and it reaches `vc_single` via `**kwargs` but has no node input. |
| Hybrid f0 (a list of methods merged by median) | `pitch_extraction.py:349-392,420-423` | Maybe. Median of rmvpe and fcpe would remove single-method octave errors. |
| Crepe periodicity gate | `pitch_extraction.py:121-143` vs `:159-173` | **Yes, for mangio-crepe:** add a periodicity threshold. |
| FCPE threshold / decoder | `pitch_extraction.py:316-324` | Low priority. |
| Prior noise scale 0.66666 and seed | `models.py:832` | **Seed: yes,** for reproducible A/B. Scale: try 0.3–0.5. |
| Protect mask smoothing | `vc_infer_pipeline.py:147-152` | **Yes:** a 2–3 frame ramp. |
| NSF U/V crossfade, `harmonic_num`, `sine_amp` | `models.py:384-441,521` | Crossfade only. The others are baked into training. |
| Output normalisation | `vc_infer_pipeline.py:292-293` | **Yes:** turn it off or apply only when over 0 dBFS. |
| fp16 | `config.py:29` | Run one fp32 A/B to rule it out. |
| x_pad / x_query / x_center / x_max | `config.py:128-145` | No. They behave fine. |
| Resample method, 48 Hz high-pass, RMS window | `vc_infer_pipeline.py:26,290`; `model_utils.py:268-269` | No. |

## Why the output is mono, and what to do about stereo

It is mono by construction. The voice changer averages channels (`voice_changer_node.py:432-434`), `remix_audio` merges any remaining channels (`audio.py:194-198`), `vc()` averages a 2-D input (`vc_infer_pipeline.py:73-74`), and the generator has one output channel (`models.py:565`). [code]

Stereo should be handled outside RVC [inference]:

- Convert the dry, de-reverbed mid (or mono) vocal, then rebuild the image in post with reverb or doubling.
- Copying the original side channel back carries ACE-Step's original voice in the reverb.
- If you do reuse the side channel, use leak-cancelled M/S, as ethanfel's node does. It removes the mid-correlated part of the side, band-limits it, and scales the width (`.../ethanfel__ComfyUI-Timbre-Transfer/stereo_reconstruction.py:76-84,100-135`). [code]

## Places where errors are swallowed

All [code]:

1. **Adapter:** any exception from the wrapper leads to `_fallback_conversion`, which returns the **input audio stamped as 44100 Hz** whatever its real rate (`R/engines/adapters/rvc_adapter.py:187-193,260-272`).
   - The `ImportError` branch is effectively dead because the wrapper catches everything first.
   - A 48 kHz ACE-Step input would come back mislabelled as 44.1 kHz, which shifts pitch and speed by about 8%.
2. **Wrapper:** any exception returns `None` (`R/engines/rvc/minimal_reference_wrapper.py:573-577`), as do the missing-model and missing-HuBERT paths (`:439,455,480`). The adapter turns `None` into a `ValueError` inside its own `try`, which lands back in finding 1 (`rvc_adapter.py:176-182`). This is how "librosa missing" produced unchanged input: `vc_infer_pipeline.py:5` imports librosa at module level, and that import fails inside the wrapper's `try` at `:402`.
3. **`vc_single`:** returns `None` for missing components, missing audio, preprocessing errors, pipeline errors, or any outer error (`vc_infer_pipeline.py:410-412,417-419,428-433,472-480`).
4. **Index load failure:** the index is silently disabled (`get_vc` `:371-373`; `load_index` `pitch_extraction.py:93-95`). The index_rate A/B then compares nothing.
5. **FCPE:** an import failure or exception silently switches to RMVPE (`pitch_extraction.py:340-346`).
6. **RMVPE download failure:** the wrapper continues anyway (`minimal_reference_wrapper.py:500-504`), and the run ends up in finding 1.
7. **`f0_file` read error:** the file is ignored (`vc_infer_pipeline.py:206-207`).
8. **Pitch options node:** an exception returns the default rmvpe options (`R/nodes/audio/rvc_pitch_options_node.py:176-188`). The engine node, on an exception, returns an adapter carrying an `error` config (`R/nodes/engines/rvc_engine_node.py:289-300`).
9. **torchaudio resample failure:** falls back to librosa (`audio.py:189-192`). This degrades rather than fails.
10. **Result cache:** the voice changer caches whatever the adapter returned, including a fallback copy of the input (`voice_changer_node.py:378-379`). The key holds all parameters (`:1206-1236`), so a fail-open result is reused on cache hits within the session. Its re-raise at `:398-402` never fires for conversion errors, because the adapter has already swallowed them.

The cheap guard: after each run, assert the output is not near-identical to the input (correlation below a bound) and that its sample rate equals the requested one.

## Bundled training: what it trains and what it costs

What it does [code]:

- It fine-tunes the full v2 synthesizer (`enc_p`, flow, `enc_q`, NSF decoder) and the discriminator, starting from the official `pretrained_v2/f0G40k.pth` and `f0D40k.pth` (`R/engines/rvc/training/trainer.py:149-175,432-444`). No parameters are frozen: there are no `requires_grad` changes in `R/engines/rvc/training/bundled_runtime/training_cli.py`.
- Defaults: 100 epochs, batch 4, lr 1e-4, fp16, c_mel 45, c_kl 1, c_fm 2 (`trainer.py:428-466`). Optional extras: multiscale mel, a loss balancer, and harmonic/TSI/TEFS losses (`trainer.py:468-475`; `training_cli.py:867-901`).
- Sample rates: 32k, 40k, 48k (`R/engines/rvc/impl/configs/`).
- Preprocessing: a −50 dB silence slicer, then 3 s clips with 0.3 s overlap, peak-scaled to 0.95 (`dataset.py:360-423`). Training uses random 0.32 s crops (`segment_size` 12800 at 40k).
- The index is built from all training features: k-means if large, then `IVF{n},Flat` with nprobe 1 (`index_builder.py:97-108`).

Cost on a 24 GB card [inference]:

- 10–30 minutes of clean singing gives roughly 200–700 clips, or about 25–90 steps per epoch at batch 8.
- Community practice is 200–500 epochs, which is about 5–40k steps. I'd expect about 1–4 GPU-hours on a 3090; time one epoch to confirm.
- 24 GB is plenty; batch 8–16 fits.

A "self-voice" model trained on ACE-Step's own vocals [inference]:

- Pick one ACE-Step voice you want as the house voice. Generate many songs with it, then separate, de-reverb, denoise and curate the vocals.
- That makes the target distribution sung, in-language and in-range. The index then retrieves sung frames, and the decoder is fine-tuned on our pitch range. That attacks the domain-mismatch artifacts directly.
- Caveats:
  - ACE-Step's timbre varies across seeds, so a model trained on mixed voices learns an average voice.
  - Separation residue in the training data gets learned too, so curation is the real cost.
  - A model like this mainly fixes consistency and artifacts. It is not a different identity.
- Do this **after** applying the three inference fixes. Otherwise we would be training around bugs.

## "Add a head" options, ranked by value for cost

All [inference]:

1. **Fix the conditioning (no training):** f0_max 1100, layer 12, k=8, and turn off forced normalisation. Each is one or two lines. This is the highest value and should come first.
2. **f0 clean-up "head" (DSP):** median filter (5 frames), octave-jump correction, voicing hysteresis plus minimum voiced and unvoiced run lengths (about 30–50 ms), and a higher RMVPE threshold. Inject it by patching `get_f0` or through the `f0_file` hook. Cheap, and it targets the click mechanism.
3. **Soft voiced/unvoiced transitions:** a 2–3 frame ramp on the protect mask and on NSF `uv` (`models.py:436-441`). A small patch.
4. **Unvoiced-band pass-through (DSP):** on frames flagged unvoiced, crossfade the >4–5 kHz band of the output with the time-aligned source. RVC keeps timing, so the two line up. Sibilants carry little identity, so this removes buzzy "s" sounds cheaply.
5. **Post-vocoder declicker/denoiser:** detect STFT transient outliers and interpolate over them, or use an off-the-shelf enhancer. Medium cost. It treats symptoms; use it only if 1–4 leave residue.
6. **Decoder-only fine-tune on singing,** with `enc_p` and flow frozen, possibly with an anti-aliased (BigVGAN-style) generator. Medium to high cost; the anti-aliased swap needs retraining.
7. **A learned GAN post-net:** high cost, last resort.

## Is RVC needed at all?

Architecture-level comparison:

- **Seed-VC 44.1k singing** (billwuhao and ethanfel nodes) [web+code]:
  - Zero-shot, using a Whisper-small content encoder, a DiT with flow matching that predicts 128-band mel at 44.1 kHz (hop 512), and the BigVGAN v2 44k vocoder.
  - It handles source-speaker leakage with a *training-time* timbre shifter (OpenVoiceV2) instead of RVC's inference-time index. Timbre comes from an in-context reference clip, and f0 is log-quantised into 256 bins and concatenated (`W/text/seedvc-2411.09943.txt:358-412`).
  - The nodes chunk with crossfades (`.../ethanfel__ComfyUI-Timbre-Transfer/seedvc_engine.py:505-571,682-704`; `.../billwuhao__ComfyUI_Seed-VC/seedvcnode.py:100-170`). [code]
  - Pros: native 44.1k output, an anti-aliased vocoder, and no per-voice training.
  - Cons: slower (diffusion steps), identity is only as good as the reference clip, and more risk of hallucination.
- **CosyVoice3 VC** (NexusTools):
  - Discrete speech tokens, a flow DiT and a HiFT vocoder at 24 kHz. HiFT **predicts f0 from the generated mel** (`.../NexusFred__ComfyUI-NexusTools/nodes/cosyvoice3_vc/architecture.py:36-43`; `upstream/hift.py:551,563`; `runtime.py:16,114-118`), and the source's f0 is never passed. [code]
  - So melody is not guaranteed. It is unsuitable for singing. [inference]
- **No conversion at all:** if identity or licensing doesn't require a fixed voice, skipping RVC removes the whole artifact class.

Recommendation [inference]: first test the fixed RVC as an extra A/B arm (patched copy, three fixes). In the same round, add one Seed-VC 44k arm with a Sayano reference clip.

## Paper vs implementation

- **VITS (Kim 2021)** [web: `W/text/vits-2106.06103.txt:243-286,325-331`]
  - The paper uses a 0.667 prior noise scale; the code matches (`models.py:832`) but never seeds it.
  - The paper trains the decoder on 32-frame windows; the code's `segment_size` 12800 at hop 400 is the same 32 frames.
  - RVC's deviation: the text encoder, MAS and duration predictor are replaced by frame-synchronous ContentVec features plus a coarse pitch embedding. Timing therefore stays locked to the source, which is good for singing.
  - Lesson: the pitch embedding is a *conditioning contract* fixed at training time (bins over 50–1100 Hz). Changing f0_max at inference silently breaks it.
- **HiFi-GAN (Kong 2020)** [web: `hifigan-2010.05646.txt:108-158,270`]
  - The paper: transposed-conv upsampling with MRF, MPD and MSD discriminators, speech at 22 kHz. It does not address aliasing.
  - RVC deviations: 40k output, NSF source injection at every stage, and more MPD periods (`models.py:1115`).
  - Lesson: high-f0 sung harmonics at 40k are exactly where non-anti-aliased GAN vocoders get metallic. Seed-VC's BigVGAN is the architectural answer.
- **NSF (Wang 2018)** [web: `nsf-1810.11946.txt:112-147,353-367,384-390`]
  - The paper uses 7 harmonics with σ=0.003 and α=0.1; RVC uses one sine (the paper's S2 variant, which the paper also found works), with the same σ and α and the same α/3 unvoiced noise and random initial phase (`models.py:404-441`).
  - In the paper the excitation is gated by ft=0 for unvoiced. That hard switch is inherited, so a correct and stable voicing decision is load-bearing.
  - The paper itself notes over-smoothing in the high band.
- **ContentVec (Qian 2022)** [web: `contentvec-2204.09224.txt:296-305,540-551`]
  - The paper picks the *output layer* (12) as the representation. Speaker information is reduced but not zero, and it rises slightly toward the last layers.
  - RVC's faiss index is an inference-time patch for that residual leakage: it pulls frames toward target training frames, much like kNN-VC [inference].
  - This implementation reads layer 11 and uses k=1. Both deviate from the paper's choice and from upstream's averaging.
  - ContentVec was trained on LibriSpeech speech, so singing is already out of domain. Removing these extra mismatches matters more for us than for speech users.
- **RMVPE (Wei 2023)** [web: `rmvpe-2306.15412.txt:72-122`]
  - The paper: 360 bins of 20 cents covering 32.7–1975 Hz, weighted-average decoding, and a **voicing threshold of 0.5**.
  - RVC uses 0.03, which trades missed voicing for spurious voicing. On clean separated vocals, a higher threshold plus hysteresis should cut voiced/unvoiced flicker [inference].
- **FCPE (Luo 2025)** [web: `fcpe-2509.15140.txt:60-131`, `fcpe-readme.txt:49-94`]
  - 16 kHz, hop 160, local-argmax decoding, threshold 0.006. The code uses the README defaults. The f0 range it is given comes from the pipeline's 50–1600.
- **Seed-VC (Liu 2024)** [web: `seedvc-2411.09943.txt:24-31,300-412`]
  - It solves leakage at training time (timbre shifter) instead of with the index trick, and identity via in-context reference instead of a speaker embedding.
  - Its f0 handling is similar in spirit to RVC's (256 log-quantised bins). Training used batch 64 for 400k steps, so it is far more general than a per-voice RVC model.
- **Protect** has no paper. It is an RVC heuristic, and its binary per-frame switch is part of the click mechanism.

The general lesson, the same as the earlier "verify training data first" rule: three of the four bugs are *silent conditioning mismatches* between training and inference (pitch bins, HuBERT layer, retrieval k). Downstream listening can't attribute them. A one-off check can: cosine similarity between `hidden_states[11]` and `[12]` on one clip, and diffing coarse bins under 1100 vs 1600.

## Suggested next A/B arm

Make a patched copy of the node on the shard with f0_max=1100, layer 12, k=8, normalisation only when over 0 dBFS, a fixed seed, and RMVPE threshold 0.3 plus a 5-frame median. Run it on the cleaned input at index 0.4 / protect 0.33 and measure clicks and 2–6 kHz energy against S1rmvpe. Also check the S2fcpe logs for a fallback, and either drop S3crepe or add a periodicity gate to it.

## Files written to disk

No code or repo docs were changed. Everything written is in the archive `/home/newub/w/vamp-interface/docs/research/sources/2026-12-20-music-pipeline-arch/web/`:

- **Saved with `raw/`, `text/` and `cards/` entries plus a `fetch-log.jsonl` line each:**
  - `vits-2106.06103`
  - `hifigan-2010.05646`
  - `nsf-1810.11946`
  - `contentvec-2204.09224`
  - `rmvpe-2306.15412`
  - `seedvc-2411.09943`
  - `fcpe-readme`
  - `fcpe-2509.15140`
  - `rvc-upstream-pipeline-main` (`RVC-Project/Retrieval-based-Voice-Conversion-WebUI`, `infer/vc/pipeline.py`)
  - `rvc-upstream-hubert-main` (`infer/hubert.py`)
- **Mis-fetch:** `fcpe-paper-guess` (arXiv 2509.01279) is an unrelated SAR-NAS paper from a wrong ID guess. It is saved, and a note line was appended to `fetch-log.jsonl`.
- **Logged 404s:** `rvc-upstream-pipeline.py`, `rvc-upstream-pipeline-head` and `rvc-upstream-models-head` (wrong paths, recorded as failed fetches).
- The bin-mismatch numbers came from an inline `python3 -c` one-off; no file was kept.
- No progress or report file was written: the brief gave none and subagents can't write `report.md`, so the parent should save this report.
