# Source-separation stage: architecture review and how to optimise it

## Bottom line

- **We are leaving speed on the table in the kijai node.** It builds the model in fp32 and then loads the fp16 weights into it, so the 8.8 s run is fp32 compute. Overlap is hard-coded to 2 and there is no TTA. [code, inference]
- **The 3-model chain is partly redundant and partly mismatched.**
  - **Gabox denoise-debleed is an instrumental-target model.** It sits in Gabox's `instrumental/` folder and its config has `target_instrument: Instrumental`. We are feeding it vocals. [web]
  - **anvuew's own card says the "less aggressive" de-reverb checkpoint already removes separation leftovers (usually strings) and off-centre harmonies.** This comes from a training alignment bug. [web]
  - **What to do:** run an A/B test of the chain without Gabox, and check which Gabox output file is actually going into RVC.
- **A vocal-separation model does not de-reverb.** Its training target is the wet vocal stem. So the de-reverb stage is justified for RVC. [inference]
- **The mask head is about 88% of the model.** It is 201 M of 228 M parameters, so "add a head" is not a cheap add-on at this config. A slim new head is (about 5 to 25 M). [code + computed]
- **The best lever is probably at the source.** ACE-Step 1.5 *base* / *xl-base* (not turbo or sft) has `extract` and `lego` tasks that work per track, including vocals. Lego gives exact (mix = instrumental + vocals) training pairs, and it may make separation unnecessary. Whether lego outputs the stem alone is not documented, so it needs a 1-hour spike. [web]

## Mel-Band RoFormer block diagram (Kim vocal config)

Config: `nodes.py:41-65`. The model is `model/mel_band_roformer.py` in the kijai repo.

1. **STFT** [code]
   - Hann window, n_fft 2048, win 2048, hop 441 (10 ms, 100 frames/s), not normalised (`:308-315`, `:427`).
   - That gives 1025 bins at 21.5 Hz each.
   - Stereo is folded into the frequency axis, interleaved (`:431`, `:343-346`).
2. **Mel band split** [code + computed]
   - `librosa.filters.mel(n_mels=60)` triangles are made binary (`:322-337`), with hand fixes at `:328` and `:333`.
   - Measured with a CPU numpy run of the repo's `mel_converter.py`:
     - Band widths go from 6 to 7 bins (about 0 to 130 Hz) up to 130 bins (19.3 to 22.05 kHz).
     - 954 of 1025 bins fall in 2 bands and 71 bins in 1, so neighbouring bands overlap by half.
   - Each band's real, imaginary and stereo values go through RMSNorm and a Linear layer to dim 384 (`BandSplit`, `:159-185`).
   - Input widths run from 24 to 520.
3. **Axial RoFormer** [code]
   - Depth 6. Each layer is a time transformer then a frequency transformer, each of depth 1 (`:302-306`, `:450-462`).
   - Attention has 8 heads × 64, separate RoPE for time and frequency (`:299-300`), and a per-head sigmoid gate (`:97`, `:115-116`).
   - The feed-forward is RMSNorm → 4× GELU.
   - The time transformer sees 60 sequences of about 801 frames per 8 s chunk. The frequency transformer sees 801 sequences of 60 bands.
   - The `flash_attn` argument is accepted but ignored; SDPA is always used (`:92`).
4. **Mask head** [code]
   - One MLP per band: 384 → 1536 → 1536 → 2×dim_in, with Tanh, then a GLU (`:188-245`). Depth 2 comes from `mask_estimator_depth: 2`.
   - The output is a complex ratio mask (cIRM) with **no bounding**. The GLU can give values above 1 and any phase rotation.
5. **Overlap averaging and iSTFT** [code]
   - Masks are scatter-added and divided by bands-per-bin (`:480-489`).
   - Then `stft × mask` (`:493`) and iSTFT (`:499`).
   - The mask works **per channel, per time-frequency bin**. It cannot move energy between channels or create energy that is not in the mix.
6. **Parameter split** [computed from the config]
   - Mask head 201.5 M, band split 3.1 M, transformers 23.7 M, total 228.2 M.

**Where bleed and artefacts get in** [inference unless marked]

- **Bins shared with harmonically locked instruments.** At 21.5 Hz × 10 ms resolution, a scalar mask per bin cannot split a vocal partial from a string or pad partial on the same bin. This is the classic source of "strings in vocals".
  - The training recipe makes it worse. The BS-RoFormer paper trains on randomly re-mixed stems from different songs, which it says are "not musically aligned" [web: bs-roformer-paper §4.3]. Real songs and ACE songs are aligned.
- **Errors spread across neighbouring bands.** Because bands overlap and masks are averaged (`:489`), a wrong mask in one band leaks smoothly into the next.
- **Low-frequency bands are wide.** Bands of about 6 bins below 1 kHz are coarser than BS-RoFormer's 2 bins per band, which helps bass separation. The Mel paper itself says the mel layout handles bass poorly [web: mel-roformer-paper §3.2].
- **Unbounded cIRM.** It can amplify, which helps "fullness" but also lets noise and bleed through. "Bleedless" fine-tunes push the mask toward more aggressive attenuation.
- **Residual stem.** Both tools compute instrumental = mix − vocals (kijai `nodes.py:163`; audio-separator `mdxc_separator.py:702`, `:735`). Every vocal the model misses ends up in the instrumental, so after RVC the original singer's ghost sits under the converted voice.
- **Chunk seams.** See the inference section below.

## Inference: kijai node vs audio-separator

| | kijai `nodes.py` | audio-separator `mdxc_separator.py` (commit 3d0d109) |
|---|---|---|
| Chunk | Hard-coded C = 352800 (8 s) `:107` | `stft_hop × (inference.dim_t − 1)` `:535`. Comes from the yaml unless `override_model_segment_size` is set or the input is under 10 s (`:436-442`, `:514-519`) |
| Overlap | N = 2 hard-coded, step 4 s `:108-109`. **Not exposed** | `overlap` arg, else the yaml's `num_overlap`, else 8 (`:111-115`). step = C / overlap `:541` |
| Window | Flat with 0.8 s linear fades (C/10) `:18-24`, `:110`. First and last chunk fades removed `:142-145`. Reflect-pad by `border` at both ends `:113-114`, `:155-156` | Hamming across the whole chunk `:565`. Counter normalisation `:583-586`. Last chunk aligned to the track end `:471-489`. No padding |
| Batch | 1 | 1. "batch_size not utilized for Roformer" `:510` |
| Precision | Module built in fp32 (`:66`), and `load_state_dict` copies the fp16 file into fp32 parameters, so **fp32 compute** [code + inference]. No autocast. ComfyUI's `inference_mode` (`ComfyUI/execution.py:759`) only stops gradients | FP32 by default. `use_autocast` or `use_native_fp16` (`execution_policy.py:56-117`). Native fp16 keeps the rotary frequencies in fp32 (`mdxc:223-232`), RMSNorm normalises in fp32 (`roformer/mel_band_roformer.py:64`), and the STFT stays fp32 with a cast at band split (`:~398-400`). Optional regional `torch.compile` (`mdxc:236-272`) |
| Normalisation | None. Mono is duplicated to stereo, other sample rates resampled (`:96-104`) | Input is peak-normalised to 0.9 when it peaks above that (`mdxc:340`; default `normalization_threshold=0.9`, `separator.py:130`). Stems are re-normalised on save (`:381-406`). **Each stage in a chain can quietly turn the level down** |
| Clipping | None. The residual can go above 1.0 | Only the peak normalisation above |

**Defaults per model in audio-separator's yaml files** [web: saved configs]

- Kim vocals: `dim_t 1101`, `num_overlap 1`. That is 11 s chunks with **no overlap, so hard seams**. Set `overlap ≥ 2` if you ever use Kim through audio-separator.
- unwa FT2 bleedless: `dim_t 801`, `num_overlap 8`. That is 8 s chunks with a 1 s step, about 8× the compute. The fine-tune trained on 485100-sample (11 s) chunks.
- anvuew de-reverb: 8 s chunks, overlap 2.
- Gabox instrumental config: 11 s chunks, overlap 2.

**What the 8.8 s means** [inference]

- 120 s plus padding gives 128 s, which is 32 chunks. That is roughly 0.2 to 0.25 s per 8 s chunk in fp32, including load and offload.

**Expected costs on the 3090, fp32** [inference — measure before relying on these]

| Setting | Chunks | Time |
|---|---|---|
| FT2 at overlap 8 | about 113 | about 25 to 30 s |
| anvuew at overlap 2 | about 30 | about 7 s |
| Gabox at 11 s chunks, overlap 2 | about 22 | about 7 s |

- fp16 or autocast should be about 1.5 to 2× faster. The model trained under AMP and the BS-RoFormer paper runs the STFT/iSTFT in FP32 and everything else in FP16, so fp16 inference stays within the training conditions.
- In fp32, SDPA cannot use the flash kernel.

## Quality knobs the kijai node does not expose

- **Overlap.** Doubling the overlap doubles the compute.
  - Benefit: seam smoothing and averaging over a little more context. In the paper, overlap-and-average beat truncate-and-concatenate on every stem except vocals [web: bs-roformer-paper §4.6].
  - Overlap 4 is a sensible ceiling. Kim's README says "you don't need to go higher than 8" [web].
- **Window shape.**
  - Hamming down-weights chunk edges, where the model has less context. That is better than kijai's flat window.
  - Cost: none. [inference]
- **fp16 / autocast and torch.compile.**
  - Effect: speed only. Quality risk is low under AMP training.
  - Cost: negative (it saves time). [inference]
- **TTA (channel swap, polarity flip, small time shift).**
  - Neither tool offers it for RoFormer models. audio-separator's MDXC path has none (`mdxc:509-588`); its TTA exists only for VR models (`separator.py:140`) and as Demucs `shifts`.
  - Cost: 2 to 3× compute for typically small gains. [code; gains are inference]
- **Ensembling.** audio-separator's `Ensembler` offers `avg/median/min/max_wave`, `avg/median/min/max_fft` and `uvr_max/min_spec` (`ensembler.py:48-75`, `:126-151`).
  - Relevant presets: `vocal_clean` (min_fft over Revive v2 + FT2 bleedless) and `vocal_rvc` (avg_wave over big_beta6x + Gabox voc_fv4) in `ensemble_presets.json:59-89`.
  - Cost: one full inference per model.
- **Chunk length.** Match the training chunk (8 s for Kim, 11 s for the unwa and Gabox fine-tunes).
  - Cost: none. [inference]

## Is the 3-model chain sensible for RVC?

1. **The vocal model is needed.** Its output is the **wet** vocal. MUSDB-style "vocals" targets include the production effects, and the paper's training simply sums stems [inference]. So no single vocal model will give a dry vocal for RVC.
2. **The de-reverb stage is justified, with side effects.** From anvuew's card [web: hf-anvuew-dereverb-readme]:
   - The dry targets were mono, single-singer recordings, so the model pushes output toward mono.
   - "Less aggressive" is a mid-training checkpoint of the 19.17 model.
   - Both of those checkpoints trained with reverb and vocal **misaligned** because of an MSST training bug. As a result they also remove separation residue ("usually strings") and part of the off-centre harmonies.
   - The `mono_sdr_20.4029` checkpoint fixes the bug. It de-reverbs more strongly but removes residue and harmonies less well.
   - For RVC, which needs a mono lead, this is mostly what we want.
   - **But:** backing vocals and reverb that the de-reverb model removes are lost from the final mix. The instrumental was already computed as mix − (wet) vocals, so they are not there either. **Route the de-reverb "reverb" residual back into the instrumental or FX bus.** [inference]
3. **Gabox denoise-debleed is likely redundant and possibly mis-routed.**
   - It is in Gabox's `instrumental/` folder (`denoisedebleed.ckpt`, per the HF file listing).
   - audio-separator pairs it with `config_mel_band_roformer_instrumental_gabox.yaml` (`models.json:42-43`), with instruments [Instrumental, Vocals] and target Instrumental.
   - Its scores on MUSDB mixes are vocals SDR ≈ 0 and instrumental 3 to 11 (`models-scores.json:54490+`). That fits a model that passes most of the input through as "Instrumental".
   - **Check which output file the chain feeds to RVC.**
   - A/B the chain without it. Add a denoise stage only if a measured noise floor justifies it. [web + inference]
4. **Post-processing the masks instead of running more models** [inference]
   - You can recover the effective mask per bin as M = Y/X from the stems, or capture it at `mel_band_roformer.py:489`.
   - Cheap options:
     - **(a) Mask sharpening:** keep |M| below 1 and raise it to a power p > 1 to get a "bleedless" dial; p < 1 gives "fullness".
     - **(b) Multichannel Wiener / EM refinement** (as in norbert or Open-Unmix) using the vocal and instrumental estimates. This is more principled, but published gains on strong models are a fraction of a dB.
     - **(c) min_fft against a second vocal model**, as in the `vocal_clean` preset.
   - (a) is nearly free and replaces a debleed model for mild bleed. None of them can remove reverb, because reverb tails overlap the dry signal in time-frequency.

## "Add a head" / fine-tune options on one 24 GB GPU, ranked by value for cost

1. **Zero-training fixes** (hours). Patch kijai to cast to fp16 or use autocast and expose overlap, or move fully to audio-separator with `use_native_fp16`, overlap 2 to 4, and chunks that match training. Drop or A/B Gabox. Route the de-reverb residual back. Add mask sharpening as a dial.
2. **Source-side spike** (about 1 hour; acestep base, 50 steps, CFG).
   - ACE-Step 1.5 `extract` ("Extract the vocals track from the audio:") and `lego` (generate a track, including `vocals` or `backing_vocals`, in the context of `src_audio`) are **base / xl-base only** [web: gh-acestep-1.5-inference-en §4-5; README model tables]. Our run used the default text2music model.
   - Test 1: run `extract` on the song we already like. It is generative, so it is not sample-exact, but RVC re-synthesises the vocal anyway.
   - Test 2: generate `[Instrumental]` via text2music, then `lego` vocals over it. The docs do not say whether lego returns the stem alone or the mix. That is the spike question.
3. **Fine-tune FT2 or Kim on ACE-domain pairs** (days of data generation plus about 1 to 2 days of training).
   - If lego returns stems alone, then mix := instrumental + vocals is exact by construction. That matches the paper's random-mixing recipe and adds the ACE codec/VAE artefact domain that the separator never saw.
   - Use the existing ZFTurbo MSST recipe: unwa used lr 1e-5, Adam, AMP, 1000 steps/epoch, no augmentation [web: cfg-unwa-kim-ft].
   - Kim says training needed a 40 GB GPU [web]. On 24 GB: batch 1 to 2, 8 s chunks, AMP, gradient checkpointing (`use_torch_checkpoint` exists in audio-separator's model, `:230`). Or freeze the trunk and train only the head plus LoRA on attention. Optimiser state for the full 228 M params is about 3.6 GB fp32 plus activations. [inference]
   - Without ground truth on real songs, evaluate on held-out lego pairs.
4. **Slim de-reverb head on the frozen trunk** (about 1 week).
   - A second `MaskEstimator` at depth 1 with expansion 1 is about 5 to 25 M parameters, versus 201 M for the stock head. One trunk pass would give both wet and dry vocals in a single model.
   - The transfer is plausible: anvuew fine-tuned the de-reverb from Kim, so the trunk features carry the needed information.
   - Blocker: we need dry/wet pairs. ACE vocals come wet, so dry vocals plus room impulse responses would have to come from elsewhere. That makes it lower value than 1 to 3.
5. **Not recommended:** building a new architecture, or training a separate de-noise model.

## Paper vs implementation

- **Band layout**
  - Paper: `librosa.filters.mel` triangles made binary; each band is twice the spacing between centres, so bands overlap by half; overlapping masks are averaged; 60 bands chosen to match BS-RoFormer's 62 [web: mel-roformer-paper §2, §3.1].
  - Code: matches (`:322-349`, `:480-489`), plus two edge-value hacks (`:328`, `:333`).
  - The paper reports gains on vocals (+0.43 / +0.58 dB at L = 6 / 9) and poor bass. Removing the overlap or using fewer bands did not help.
  - BS-RoFormer used non-overlapping bands: 2 bins per band below 1 kHz up to 48 bins per band at 8 to 16 kHz.
- **Depth and width**
  - Mel paper: L = 6 / 9, MUSDB18HQ only.
  - BS paper: D = 384, L = 12, 8 heads, dropout 0.1, 93.4 M parameters.
  - Kim: depth 6, time and frequency transformer depth 1 each, dropout 0, "more data than the paper" [web: Kim README].
- **Mask head**
  - BS paper: one MLP per band, Tanh hidden layer of size 4D, then FC + GLU, giving a real/imaginary cIRM; Ŷ = M̂ ⊙ X [web: bs §3.1, §3.3].
  - Code: Kim uses **two** hidden layers (`mask_estimator_depth: 2`). That is where 201 M of the 228 M parameters go.
- **Loss**
  - Paper: time-domain MAE plus multi-resolution STFT MAE at windows 4096 to 256, hop 147.
  - Code: identical (`:520-540`; config `:60-63`).
- **Chunking and overlap**
  - Paper: 8 s training segments. Overlap-and-average with a 4 s hop is used for Mel-RoFormer. BS-RoFormer submitted to the challenge with truncate-and-concatenate, which was slightly better for vocals only.
  - kijai is a faithful overlap-and-average at overlap 2, with 0.8 s fades.
  - audio-separator uses Hamming-weighted overlap-and-average with model-dependent overlap. Kim's yaml at overlap 1 is worse than either paper method.
- **Precision**
  - Paper: STFT/iSTFT in FP32, everything else FP16.
  - audio-separator's native fp16 path reproduces exactly that split.
  - kijai runs everything in fp32: slower, with no quality gain expected. [inference]
- **Training data and augmentation, and why there is bleed**
  - Paper: stems are randomly re-mixed across songs (not musically aligned), ±3 dB gain, 10% stem dropout to silence, segments louder than −50 dB, MUSDB18HQ plus 500 in-house songs [web: bs §4.3].
  - Models trained on unaligned mixes underfit harmonically locked vocal-instrument overlap. That is the residual community fine-tunes target with "bleedless" variants. [inference]
  - The BS paper itself notes the outputs sound "sharp and less foggy", which producers liked less [web: bs §4.5].
  - unwa FT config: no augmentation, lr 1e-5. The training data is not stated anywhere we found. [web: cfg]
  - anvuew: mono single-singer dry vocals, plus the alignment-bug side effect described above. [web]
  - Gabox: no README, no training details. [web: HF API]

## Weight licences

| Model | Licence | Source |
|---|---|---|
| Kim MelBandRoformer | MIT | HF `KimberleyJSN/melbandroformer` card, `license: mit` [web] |
| anvuew de-reverb (all checkpoints) | **GPL-3.0** | HF card [web]. Fine for internal use; distributing the weights or a derived model brings GPL obligations [inference] |
| unwa Kim FT / FT2 / FT2 bleedless | **Not stated** | HF `pcunwa/Kim-Mel-Band-Roformer-FT` has no README or licence metadata [web]. Treat as all rights reserved; it is a derivative of MIT Kim |
| Gabox (incl. denoisedebleed) | **Not stated** | HF `GaboxR67/MelBandRoformers` has no README or licence [web] |

- audio-separator code: MIT (`LICENSE`) [code].
- kijai node: `pyproject.toml` points to a LICENSE file that is missing from our clone [code].
- ACE-Step 1.5: MIT [web].
- The papers: CC BY 4.0 notice in the Mel-RoFormer PDF [web].

## What I wrote to disk

All paths are under `/home/newub/w/vamp-interface/docs/research/sources/2026-12-20-music-pipeline-arch/`.

- `repos/python-audio-separator/`: shallow clone at **3d0d109de0cf0905af37df89f2ad4414ad94ff9a**, committed 2026-12-13.
- `web/` (raw / text / cards / fetch-log.jsonl), written by `save_source.py`:
  - Papers: `mel-roformer-paper` (arXiv 2310.01809 PDF), `bs-roformer-paper` (arXiv 2309.02612 PDF).
  - Model cards: `hf-kim-melbandroformer-readme`, `gh-kim-vocal-model-readme`, `hf-anvuew-dereverb-readme`.
  - Configs: `cfg-unwa-kim-ft`, `cfg-anvuew-dereverb`, `cfg-gabox-inst`, `cfg-as-gabox-inst`, `cfg-as-unwa-kim-ft`, `cfg-as-kim-vocals`, `cfg-kim-vocals-orig`.
  - ACE-Step: `gh-acestep-1.5-readme`, `gh-acestep-1.5-tutorial-en`, `gh-acestep-1.5-inference-en`.
  - Failed fetches, logged: `hf-unwa-kim-ft-readme` (404), `hf-gabox-melbandroformers-readme` (404), `gh-kim-license` (404).
- **Not saved:** HF model-API JSON listings for the repo file lists and licence tags. I queried those with plain curl, so they are not archived.
- **Scratch:** a CPU-only numpy computation of the band layout and parameter counts, run inline. No files were kept.
- No repo files were edited and no GPU jobs were run.
