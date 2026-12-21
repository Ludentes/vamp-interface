---
status: live
topic: music-generation
---

# DiffSinger voicebanks: architecture, levers, Frankensteins and voice travel

What our four installed DiffSinger voicebanks are made of, what we can change at inference, what we could train,
which parts can be swapped between banks, whether voices can be morphed, and what each lever needs licence-wise.
Follows `2026-12-21-guide-voice-humanising.md`.

- Probes, outputs and clips: `exp_output/diffsinger_arch/` (`progress.md`, `report.md`, every probe script and its
  `.txt` output, `listen/` with 17 private probe clips).
- Sources: `docs/research/sources/2026-12-21-diffsinger-architecture/` (openvpi/DiffSinger docs and source,
  MakeDiffSinger, SingingVocoders, SOME, the DiffSinger paper, OpenUtau's DiffSinger classes, the community vocoder
  page, chiaki-vocoder, OpenUtau-chiaki, RVC_IN_OPENUTAU, the Awata repo, a Groningen fine-tuning thesis; one 404:
  qiuqiao/SOFA README). OpenUtau source was also read from our local clone `~/w/openutau/src` (upstream
  `openutau/OpenUtau`, commit 3e6360b, 2026-12-19).
- Banks: Awata Weak DS v3, CHiAKi v1.8.1, Oktyabrina DS v1.1, Daisuke DS v114.1 (wavenet), under
  `~/w/openutau/xdg-data-cand/OpenUtau/Singers/` (CHiAKi is a symlink into `xdg-data`).

## Short answer

- A DiffSinger voicebank is five small networks chained by OpenUtau: a **linguistic encoder** (phonemes to 384-d
  vectors), a **duration model**, a **pitch model**, an optional **variance model** (tension, voicing, breathiness,
  energy curves) and the **acoustic model** (score + f0 + curves + speaker vector to a 128-bin mel), then a
  **vocoder** (NSF-HiFiGAN, mel + f0 to audio). The acoustic model is a FastSpeech2-style encoder whose output is a
  frame-level condition; a ConvNeXt auxiliary decoder makes a rough mel; a rectified-flow decoder (LYNXNet or
  WaveNet backbone) refines it from depth `max_depth` down to 0 in `steps` steps ("shallow diffusion").
- Everything the acoustic model knows about expression arrives as numbers **added to one 384-d condition vector per
  frame**: pitch, speed, key shift, each variance curve through its own `Linear(1, 384)`, and the speaker vector.
  A curve the network was not trained with has no weights to enter by. That is why Awata cannot take tension.
- **Speaker embeds are private to each bank.** Each `.emb` file is one 384-float row (or a weighted mix of rows) of
  the bank's own learned speaker table. Cross-bank cosine between embeds is about 0, within-bank 0.55-0.91. All four
  acoustic models were trained independently (median per-tensor weight cosine 0.00-0.01 between Oktyabrina and
  Daisuke, same author and identical architecture). No StyleGAN-style mixing across banks: no shared W space and no
  model-soup base. The vocoders are the exception: they share the openvpi base (cosine 0.988).
- **Swappable across banks:** the vocoder (all four use the same mel spec; verified by render); score-level outputs
  (durations, f0 curves) with a phoneme remap; variance curves into a bank that has the same inputs, with rescaling.
  **Not swappable:** speaker embeds, encoders, decoders, weights.
- **Travel inside one bank works** (OpenUtau already mixes embeds linearly per frame), the sound moves gradually, not
  in jumps, but **extrapolating past a stored embed buys almost nothing** (2x beyond lands at about 1.1x).
  **Travel across banks** needs a model that holds both voices (training) or audio-level voice conversion.
- **No LoRA or adapter exists**, officially or in forks we found. Fine-tuning from a `.ckpt` with parameter freezing is
  the supported route. None of our banks ships a `.ckpt`; only the CHiAKi vocoder does (Apache-2.0, with
  discriminators for fine-tuning).
- **Commercial-clear levers:** everything on Awata (modification allowed with credit), the CHiAKi vocoder
  (Apache-2.0) on any bank, CHiAKi's curves as shipped. Oktyabrina and Daisuke: no lever ships without the author's
  permission, and their bundled vocoder is CC BY-NC.

## Architecture, end to end

Read from the ONNX graphs (`onnx_io.txt`, `layer_probe.txt`, `backbone_probe.txt`, `spk_trace.txt`) and from
openvpi/DiffSinger source (`modules/fastspeech/acoustic_encoder.py`, `modules/toplevel.py`, `modules/core/reflow.py`,
`modules/backbones/{lynxnet,wavenet}.py`, `modules/aux_decoder/convnext.py`, `deployment/exporters/acoustic_exporter.py`).

### The chain OpenUtau runs

1. **Phonemizer** (C#, per language) turns lyrics into phonemes; each bank's `dsdict*.yaml` / `phonemes.json` maps
   them to token ids. Awata, Oktyabrina and Daisuke share the hhskt-style Russian names (`ru/m`, `ru/y`, `ru/ly`);
   CHiAKi uses its own (`ru/Y`, `ru/lj`) and has 1087 tokens over 29 language slots.
2. **Duration model** (`dsdur`): its own linguistic encoder (`tokens, languages, word_div, word_dur` to
   `encoder_out [n_tokens, 384]`), then `dur.onnx` (`encoder_out, x_masks, ph_midi, spk_embed` to `ph_dur_pred`).
3. **Pitch model** (`dspitch`): linguistic encoder on phoneme durations, then `pitch.onnx` (`encoder_out, ph_dur,
   note_midi, [note_rest], note_dur, pitch, expr, retake, spk_embed, steps` to `pitch_pred`, a frame-level MIDI
   curve). `expr` is the PEXP expressiveness curve; `retake` marks frames to regenerate. Rectified flow.
   OpenUtau runs it only on "Load rendered pitch" or live pitch mode.
4. **Variance model** (`dsvariance`, CHiAKi/Oktyabrina/Daisuke only): `encoder_out, ph_dur, pitch` plus the current
   value of each curve and a per-curve `retake` mask, to `*_pred` curves. Rectified flow.
5. **Acoustic model**: `tokens, languages, durations, f0, [variance curves], [gender], [velocity], spk_embed, depth,
   steps` to `mel [frames, 128]`.
6. **Vocoder**: `mel, f0` to waveform at 44.1 kHz, hop 512.

The speaker vector (`spk_embed`) is fed to every model of the chain, but each model has **its own** speaker table:
Awata's duration and pitch embeds differ from its acoustic embeds of the same name (`embed_weight_probe.txt`).

### Inside the acoustic model

- **Encoder** (`fs2`): token embedding + language embedding + duration embedding, 4 transformer layers, hidden 384,
  2 heads of 192 with RoPE, FFN 1536 (kernel 3 for Awata and CHiAKi, 7 for Oktyabrina and Daisuke). Then expanded
  to frames by duration.
- **Mix-LN**: in Awata, Oktyabrina and Daisuke the speaker vector also modulates the LayerNorm gain and bias of
  encoder layers 0 and 2 (`layer_norm{1,2}.affine`, 768 = 2x384; traced from `spk_embed` into
  `/fs2/encoder/layers.{0,2}/op/layer_norm*/affine/MatMul`). CHiAKi has plain LayerNorms: its speaker vector only
  adds to the condition.
- **Condition**: `condition = encoder_out[frame] + spk_embed + pitch_embed(log(1 + f0/700)) + Σ variance_embed(curve) +
  key_shift_embed(gender) + speed_embed(velocity)`. Each embed is `Linear(1, 384)`. With `use_variance_scaling`
  the curves are scaled first (dB/96, tension/10).
- **Auxiliary decoder**: ConvNeXt, 6 blocks of 512 channels, kernel 7: a fast, smooth mel guess from the condition.
- **Flow decoder** (`diffusion.velocity_fn`): rectified flow in all four banks (the openvpi default since v2.4.0).
  Awata: LYNXNet, 6 layers of 1024 channels. CHiAKi: LYNXNet, 6 layers of 768. Oktyabrina and Daisuke: WaveNet,
  20 residual layers of 512 channels (dilated conv 1024). The condition enters every layer through a 1x1
  `conditioner_projection`.
- **Shallow diffusion**: noise is added to the auxiliary mel to time `depth`, and the flow decoder integrates from
  there to 0 in `steps` steps. `depth` is capped by `max_depth` (Awata 0.6, CHiAKi 0.3, Oktyabrina/Daisuke 0.6).
  OpenUtau sends `min(Preferences.DiffSingerDepth = 1.0, max_depth)`, so we already run at full depth; our harness sets
  acoustic 20, variance 40, pitch 10 steps.
- **Mel**: 128 bins, 40-16000 Hz, slaney, natural-log magnitude, 44.1 kHz, hop 512, window 2048 in all four banks.
- Parameters: Awata acoustic 71.5 M, CHiAKi 51.2 M, Oktyabrina and Daisuke 97.5 M each.

### CHiAKi's graph surgery

CHiAKi's acoustic ONNX contains 248 hand-built nodes (`cw_*`, `fr_*`) that are not in the openvpi exporter
(`chiaki_graft_probe.txt`): token and duration rewriting (the "automatic vf on phrase-initial vowels"), an offset
added to `tension`, a grafted breathiness embed (`cw_breath_w`, `cw_breath_b`: a `Linear(1, 384)` added to the
condition, outside `fs2.variance_embeds`) and a mel post-correction (the final `mel` is a weighted sum, with
AveragePool smoothing). Its variance ONNX is two variance networks merged into one graph (`br_` prefix for
breathiness). This proves that editing an exported ONNX (adding inputs, curve offsets, mel EQ) is a working lever,
and the author's README says so ("clarity and spectral correction" built in).

### Speaker embeds and voice colours

- `.emb` = 384 little-endian float32 (1536 bytes). openvpi's exporter writes rows of the trained `spk_embed` table,
  or a named weighted mix (`export.py --export_spk alias=a:0.5|b:0.5`).
- OpenUtau (`DiffSingerSpeakerEmbedManager.PhraseSpeakerEmbedByFrame`): per frame, the voice-colour curves give a
  weight per sub-bank (curve value × 0.01); if the weights sum above 1 they are normalised, otherwise the note's own
  sub-bank gets the remainder. The frame's vector is the weighted sum of the bank's embeds. So mixing is linear
  interpolation inside the convex hull; OpenUtau's curves cannot extrapolate.
- **A new `.emb` file is a free lever**: any 384-float vector listed in `dsconfig.yaml` `speakers:` and in
  `character.yaml` subbanks becomes a selectable voice colour. Writing interpolated or extrapolated vectors needs no
  training (licence permitting, see below).
- Geometry (`embed_weight_probe.txt`): within-bank cosine Awata 0.60-0.87, Oktyabrina 0.57-0.79, Daisuke 0.55-0.91;
  cross-bank -0.11 to +0.11. Norms differ per bank (Awata 1.3-1.4, Daisuke 1.1, Oktyabrina 0.9, CHiAKi 0.6).

### Per-bank ONNX inputs

| | Awata Weak v3 | CHiAKi v1.8.1 | Oktyabrina v1.1 | Daisuke v114.1 |
|---|---|---|---|---|
| Acoustic inputs beyond tokens/languages/durations/f0/spk/depth/steps | gender, velocity | tension, breathiness (grafted), gender, velocity | voicing, tension, velocity | voicing, tension, velocity |
| Backbone | LYNXNet 6×1024 | LYNXNet 6×768 | WaveNet 20×512 | WaveNet 20×512 |
| Mix-LN speaker | yes | no | yes | yes |
| max_depth | 0.6 | 0.3 | 0.6 | 0.6 |
| Pitch shift augmentation (GENC range) | ±3 st | −12/+5 st | none (no gender input) | none |
| Voice colours | 7 | 1 | 4 (normal, open, falsetto, whisper) | 7 |
| Duration / pitch / variance models | yes / yes (expr, note_rest) / no | yes / yes (expr) / breathiness + tension | yes / yes (one pitch embed) / voicing + tension | yes / yes / voicing + tension |
| Vocoder | openvpi pc_nsf_hifigan 2025.02 | chiaki_vocoder 2026.12.1 | pc_tgm_hifigan_100 | pc_tgm_hifigan_100 (same file) |
| Vocoder licence | CC BY-NC-SA 4.0; producing commercial work is allowed | Apache-2.0 | CC BY-NC 4.0, "do not generate revenue with the vocoder directly" | same |

## Inference-time levers

### Curves that reach a network (OpenUtau, per bank)

| Curve | Reaches | Awata | CHiAKi | Oktyabrina | Daisuke |
|---|---|---|---|---|---|
| PITD, notes, vibrato | f0 to acoustic and vocoder | yes | yes | yes | yes |
| PEXP (expr) | pitch model, only when its pitch is loaded | yes | yes | yes | yes |
| Voice colour (CLR, per-colour curves) | spk_embed of every model | 7 colours | 1 (no effect) | 4 | 7 |
| GENC | acoustic `gender` (key-shift embed) | yes (±3 st) | yes (−12/+5) | **cosmetic** | **cosmetic** |
| VELC | acoustic `velocity` (speed embed) | yes | yes | yes | yes |
| TENC | added to predicted tension (value/20) | cosmetic | yes | yes | yes |
| BREC | added to predicted breathiness (dB) | cosmetic | yes | cosmetic | cosmetic |
| VOIC | added to predicted voicing (dB) | cosmetic | cosmetic | yes | yes |
| ENE | energy | cosmetic everywhere | | | |
| SHFC (tone shift) | shifts the f0 the acoustic sees; the vocoder keeps the true f0 | yes | yes (stay above −7 st) | yes | yes |
| DYN | gain on the rendered audio, after the networks | post-gain only | | | |

Global settings: acoustic `steps` (20), variance steps (40), pitch steps (10), `depth` (already at each bank's max).

### Levers outside the networks

- **Edit predicted curves** before the acoustic model: pitch (done in P1/P2), and for banks with a variance model,
  tension/voicing/breathiness. These are the strongest expression levers we have without training.
- **New voice colours** by writing `.emb` files (mixes, small extrapolations), see *Travelling*.
- **Vocoder swap**: any of the three vocoders works with any bank (identical mel spec). The CHiAKi vocoder is the only
  Apache-2.0 one; its README reports blind wins over pc_nsf_hifigan on full songs (8/3/1) and high lines (4/0),
  but losses on tone shift (1/11) and inhales.
- **Vocoder fine-tune** on a target voice: SingingVocoders `ft_hifigan.yaml`, "about 2000 steps for a small dataset";
  chiaki-vocoder ships `_GD.ckpt` (generator + discriminators) for exactly this.
- **ONNX surgery** (as CHiAKi does): add curve offsets, constant expression inputs, mel EQ or smoothing inside the
  graph. Legal only where the bank's terms allow modification (Awata).
- **Sampler**: steps and depth are exposed; the flow sampler draws fresh noise per render, so two renders of the same
  score differ (our run-to-run vowel-envelope distance is about half the distance between two Awata voice colours,
  `noise_floor.txt`). Seeding needs a patched graph or a fixed-noise input.

## Frankensteins: what can be combined

### Weight level

No shared base between any two banks (`embed_weight_probe.txt`): median per-tensor cosine 0.005 for
Oktyabrina vs Daisuke acoustic (246 same-name tensors, none identical), 0.002 Awata vs CHiAKi; the same for their
pitch, variance and duration models. Weight interpolation (model soup, task arithmetic) between banks would average
unrelated networks. The vocoders are the one shared lineage: tgm_hifigan is a fine-tune of openvpi pc-nsf-hifigan
(median cosine 0.988), so interpolating those two vocoders is plausible, but tgm is CC BY-NC.

### Component swap table

| Part from → into | Verdict | Why |
|---|---|---|
| Vocoder, any bank → any bank | **compatible** | Same 44.1 kHz / hop 512 / 128-bin / 40-16000 Hz / slaney / ln-mel spec; rendered c04-c06 |
| Durations, any → any | compatible with remap | A phoneme-duration sequence; needs the same phonemes (Awata/Oktyabrina/Daisuke share names, CHiAKi needs a name map) |
| Pitch curve, any → any | **compatible** | It is just f0; e.g. CHiAKi's or Oktyabrina's pitch model output can drive Awata's acoustic |
| Variance curves, between CHiAKi / Oktyabrina / Daisuke | compatible with remap | Same feature definitions (tension = logit of harmonic ratio, voicing/breathiness = dB RMS), but each acoustic learned its own range: Oktyabrina predicts tension −9…+4, CHiAKi −1.6…+3 on the same phrase. Rescale (z-score) before feeding. Unscaled CHiAKi tension into Oktyabrina (c07) broke the line: Whisper hallucinated a held vowel |
| Variance curves → Awata | incompatible | Awata's acoustic has no input for them |
| Speaker embed, across banks | incompatible | Private tables, cosine ≈ 0. Oktyabrina's embed in Awata (c08, norm-matched) still sounds like an Awata variant, as does the zero vector (c09): the foreign vector is just an off-manifold point in Awata's space |
| Linguistic encoder, acoustic parts | incompatible | Independent weights; different FFN kernels and decoder widths |

### Rendered probes

`exp_output/diffsinger_arch/render_probe.py` runs the ONNX parts directly on CPU (no OpenUtau): one Russian phrase
"мама мыла раму", hand-set phoneme durations, a hand-made f0 line with glides and light vibrato, so every arm gets the
same score. Clips (320 kbps mp3, no metadata) in `listen/`, descriptions in `listen/clips.jsonl`. Whisper medium
(CPU, int8) as a rough intelligibility check; the phrase is a cliché Whisper knows, so read the error as coarse, and
these are single renders.

| Clip | Combo | Whisper | CER |
|---|---|---|---|
| c01 | Awata native | Мама мыла раму | 0.00 |
| c02 | Oktyabrina native (own variance) | Мама, мы вариму | 0.29 |
| c03 | CHiAKi native (own variance) | Мам, ам, рена, раму | 0.36 |
| c04 | Awata acoustic + CHiAKi vocoder | Мама мыла раму | 0.00 |
| c05 | Oktyabrina + Awata's openvpi vocoder | Мамамой Вараму | 0.43 |
| c06 | Oktyabrina + CHiAKi vocoder | Мамаме Вараму | 0.36 |
| c07 | Oktyabrina, tension from CHiAKi (unscaled) | hallucinated held vowel | 1.79 |
| c08 | Awata with Oktyabrina's embed | Мама, милая му | 0.29 |
| c09 | Awata with zero embed | Мама, мила, раму | 0.07 |

The hand-set durations suit Awata's timing better than the others' (their "мы" loses the "л"), so compare within a
bank, not across. Listening is still owed: c04 against c01 is the one that matters (commercial-clear vocoder).

## Travelling: morphing one voice into another

### Inside one bank (probed on Awata)

- t01: one phrase whose embed travels linearly 1_original → 4_vivid → 5_mature over the phrase, frame by frame, as
  OpenUtau's voice-colour curves would. Projected on the original→mature axis of the two static renders, the six
  vowels sit at +0.17, +0.50, +0.45, +0.41, +0.65, +0.94 (`travel_probe.txt`). The ends land where they should and
  there is no jump, but the middle steps are inside the run-to-run noise (about ±0.15, one outlier 0.45,
  `noise_floor.txt`). Movement is gradual, not linear in any measurable sense.
- Extrapolation: 2×vivid − original lands at 1.0-1.3 on the original→vivid axis (mean 1.1), 3×vivid − 2×original at
  0.7-1.7 (mean 1.0) with more off-axis drift. Past the stored embeds the voice stops moving along the line and
  starts wandering. Small extrapolations (≤1.5x) are safe to try by ear; large ones are not a "more vivid" dial.
- t07 (cute → dark) and t08 (midpoint of original and mature) behave the same way.
- Whisper read the travelled and extrapolated phrases about as well as the statics (CER 0.21-0.43 vs 0.29 for
  static vivid and mature).

### Across banks

The embed spaces are private, so a straight line from an Awata embed to an Oktyabrina embed is meaningless inside
either network. The routes:

1. **A model that contains both voices**: train or fine-tune one multi-speaker acoustic model on both datasets; its
   table then holds both speakers and OpenUtau's colour curves morph between them. Needs both voices' recordings.
   Cost: like training a bank (below).
2. **A learned mapping between embed spaces**: not meaningful; the networks behind the spaces differ, so a mapped
   vector would still render with the target bank's voice.
3. **Crossfade two renders** of the same score from two banks (same durations and f0): cheap, but a crossfade of two
   voices is heard as two singers, not a morph.
4. **Audio-level voice conversion with a time-varying target**: render with one bank, convert with a zero-shot SVC
   whose speaker condition is a vector (Seed-VC, SoulX-Singer-SVC) and interpolate that vector over time. This is the
   only training-free cross-voice morph. It also covers "morph into ACE's own voice" (P3 of the humanising plan).
5. **ACE's side**: ACE-Step takes timbre from the audio it covers and from text tags; we have no measured
   speaker/timbre vector to interpolate yet. The ACE-direct research (another thread) owns that question; see
   `2026-12-21-ace-lora-survey.md` (LoRAs copy timbre) and the backlog item *Remove the middle man*.

## Training levers

From openvpi/DiffSinger `BestPractices.md`, `ConfigurationSchemas.md`, `GettingStarted.md`, `basics/base_task.py`,
MakeDiffSinger, SingingVocoders.

- **Full training** of acoustic and variance models from `transcriptions.csv` (`name, ph_seq, ph_dur`; variance adds
  `ph_num, note_seq, note_dur`) and wavs. Labelling: AudioSlicer → MinLabel → MFA forced alignment
  (MakeDiffSinger), RMVPE for f0, Vocal Remover for harmonic/noise separation (needed for voicing/breathiness/tension),
  SOME or GAME for MIDI. A Groningen thesis reports a fine-tuned DiffSinger on 15-30 minutes of German matching a
  model trained from scratch on 3 hours; labelling "up to 20 hours of expert labor" per dataset.
- **Fine-tuning** from a `.ckpt`: `finetune_enabled`, `finetune_ckpt_path`, `finetune_ignored_params` (drop
  `txt_embed`/`spk_embed` when phoneme or speaker sets change), `finetune_strict_shapes`. Loading is non-strict, so a
  new `variance_embeds.tension` layer simply starts random while the rest loads; the docs warn that changing
  functionality while fine-tuning "may be even slower than training from scratch".
- **Freezing**: `freezing_enabled`, `frozen_params` by prefix (e.g. freeze `model.fs2` while training the aux
  decoder). This is the closest thing to an adapter.
- **Adding tension/voicing/breathiness to an existing acoustic model** = fine-tune with `use_*_embed: true` on data
  from which those curves can be extracted. The new embeds learn the mapping; the decoder must relearn to use them.
  Needs singing data for the same voice (or accept that the voice shifts toward the new data).
- **Variance model for a bank without one** (Awata): train `dsvariance` on labelled singing data, but its curves are
  useless to Awata's acoustic, which has no inputs for them. A variance model only helps together with the acoustic
  fine-tune above.
- **New speaker embed**: add a dataset as a new `spk_id` and fine-tune (`finetune_ignored_params: model.fs2.spk_embed`
  if the speaker count changes). Mixing stored embeds needs no training.
- **Vocoder fine-tune**: SingingVocoders, `ft_hifigan.yaml`, ~2000 steps on a small dataset; freeze the MPD for short
  runs. The chiaki-vocoder author spent about 230 cloud GPU hours on the full from-scratch vocoder.
- **LoRA / adapters**: none in openvpi/DiffSinger (one unrelated issue hit), none in the forks found (GitHub search
  2026-12-21). The models are small (50-100 M parameters); full fine-tuning with freezing is cheap enough that LoRA
  buys little. A hand-written LoRA on the flow decoder's linear/conv layers is possible but unvalidated.
- **From ONNX only?** The supported route needs the authors' `.ckpt`. None of our four banks publishes one (the Awata
  repo offers only the ONNX zip and an RVC model). Rebuilding a state dict from ONNX initializers is technically
  possible (named tensors keep openvpi names; ~20 MatMul weights were renamed by the exporter and need mapping), but
  CHiAKi forbids "convert the model back into a trainable form", Daisuke forbids reverse engineering and model
  extraction, Oktyabrina forbids porting. Only Awata permits modification.
- Compute: acoustic/variance models train on one consumer GPU (the docs' configs target 24 GB); expect a day or two
  of GPU per model for a fine-tune, more from scratch.

### A third route seen in the wild

RVC_IN_OPENUTAU (GitHub, active December 2026) builds a DiffSinger-compatible voicebank by wrapping a
score-to-content-vector ONNX front end and an RVC decoder into an `acoustic.onnx` OpenUtau runs unchanged. It shows
OpenUtau only cares about the ONNX interface; any network that honours it can be a "voicebank". Not tested.

## Licences per lever

| Lever | Awata | CHiAKi | Oktyabrina | Daisuke |
|---|---|---|---|---|
| Use renders in sold songs | yes | yes (credit "Vocal" or "Guide Vocal: CHiAKi (DiffSinger)") | author's permission | author's permission |
| Curves, colours, steps (inference) | yes | yes | private until permission | private until permission |
| New `.emb` files / embed mixing | yes (modification allowed) | no: "don't modify the model files (.onnx and embeds/)" applies when embedding; weight extraction banned | config edits only | config edits only |
| ONNX surgery | yes | no | no | no (reverse engineering banned) |
| Vocoder swap | yes; CHiAKi vocoder Apache-2.0 | yes | yes technically; tgm vocoder is NC, swapping to CHiAKi's is cleaner | same |
| Fine-tune / ckpt rebuild | allowed with credit; no ckpt published | banned (weight extraction, merging, porting) | banned (porting) | banned (porting, extraction) |
| Derived models trained on its audio | allowed with credit | research/non-commercial only; contact for commercial | porting/voice cloning banned | banned |
| Voice conversion of its renders (guide → other voice) | yes | explicitly allowed with "Guide Vocal" credit | banned ("voice cloning such as RVC") | banned |
| Cross-bank Frankenstein | only parts from Awata + CHiAKi vocoder ship | CHiAKi's curves feeding another bank: weights untouched, but treat as private | private only | private only |

All renders in `exp_output/diffsinger_arch/listen/` are private research. The only combinations that could ship today:
Awata with any of its own levers, Awata + CHiAKi vocoder, CHiAKi as shipped. Oktyabrina/Daisuke combos ship only after
written permission, and then with a non-NC vocoder.

## Recommendation for a less synthetic guide (commercial-clear first)

Ranked by expected gain per cost:

1. **Keep the pitch work** (P1 pexp + vibrato, already adopted): the flat line was the largest synthetic cue.
2. **CHiAKi vocoder on Awata** (c04): one config line, Apache-2.0, intelligibility unchanged in the probe. A/B by ear
   and through ACE (guide-leak similarity, in-note movement). Cost: an hour.
3. **CHiAKi with its variance model and edited TENC/BREC curves** as the commercial-clear expressive guide (RU and EN
   both trained): the only commercial-clear bank whose acoustic takes expression curves. Randomised per-phrase tension
   and breathiness offsets, like the vibrato in P2. Cost: harness change (variance curves in `Program.cs`, owned by
   another agent), a probe day.
4. **Awata voice-colour work**: mixes of the 7 stored colours and new `.emb` files within about 1.5x of a stored
   colour, chosen by ear and by ACE's copy metrics. Cheap; expect small gains; no extrapolation dial.
5. **SVC of the guide into ACE's own voice** (P3, SoulX-Singer-SVC): changes timbre, keeps our pitch and timing; also
   the only route to cross-voice morphing. Allowed for Awata and CHiAKi renders.
6. **Our own voicebank** from a licensed singer (contracted recordings, 0.5-3 h, MFA/RMVPE/VR labelling, tension and
   voicing on): the clean commercial path to expression inputs. Cost: recording + about 20 h labelling + 1-2 GPU-days
   per model. Only if 2-5 leave ACE copying synthetic artefacts.
7. **Not recommended**: rebuilding Awata's ckpt from ONNX to add tension (legal for Awata but needs singing data of
   Awata's six source datasets, some non-commercial, and a reconstruction step nobody has published); any
   Oktyabrina/Daisuke lever before permission; cross-bank weight mixing (no shared base).

## Listening verdict (Kirill, 2026-12-21)

`probe_c01` (Awata native), `probe_c04` (Awata + CHiAKi vocoder) and `probe_t01` (Awata colour travel original →
vivid → mature): "I can't tell the difference between the 3."

- Kirill, same day: "That was 1 3 sec fragment. Too early for definitive results." So: **inconclusive, not
  dropped.** The probes were single ~3 s renders, and two renders of the same input differ by about half a colour step.
- Fair test, deferred behind electro-swing: a full verse per arm, several renders, and judged where it matters — in
  ACE takes (does ACE sound less synthetic with the CHiAKi vocoder or a blended colour on the guide?), blind A/B.
- Order unchanged meanwhile: pitch work (kept), a different singer with expression inputs (running in
  `exp_output/guide_singers_ru/`), the vocoder and colour arms when there is GPU time, conversion into ACE's voice (P3),
  and removing the audio guide (`2026-12-21-ace-direct-conditioning.md`).
