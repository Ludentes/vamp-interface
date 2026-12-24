# Citation check: number guide chapters (not the generator chapter), 2026-12-24

Checked against saved papers, authors' code and our own documents. `D/` = `docs/research/sources/2026-12-24-number-guide/text/`. Line numbers are in `docs/number-guide/`.

## Counts

| Rating | Count |
|---|---|
| FAITHFUL | 30 |
| GENEROUS | 17 |
| MISATTRIBUTED | 6 |
| OVERREACH | 12 |
| NO SOURCE FOUND | 3 |
| total | 68 |

## Fix first

- **SG1** (MISATTRIBUTED, singer.md:107; claims.md:36 (singer-copied)): Awata sang «флешки» with a soft l. We gave the singer hard-l phonemes and at the same time wrote «флэ́шки» in ACE's lyrics. In the new covers the start of the vowel moved from 2392-2555 Hz to 1165-2313 Hz.
- **LE3** (MISATTRIBUTED, learning.md:43): fool several judges + mel difference (weight 45) + extra sound losses *(source: the CHiAKi vocoder's own notes)*. The 2 · judge's features is HiFi-GAN's weight.
- **SG6** (MISATTRIBUTED, singer.md:111-113): Lengths: the difference from the recorded lengths. Pitch and tension: the same kind of flow loss as the acoustic network (walk from noise to the recorded curve).
- **SG2** (OVERREACH, singer.md:107; claims.md:36): The sound changed. We changed the guide and the lyric text together, so we do not know which of the two did it.
- **SC1** (OVERREACH, score.md:99; claims.md:33): In our first slow blues 65 % of the singing time went to syllables longer than one second, and 49 % of the words were understood. But our jazz had even more long syllables (69 %) and kept 81 %. So long vowels may cost words, together with slow lines; we have not separated the two.
- **WO7** (OVERREACH, words.md:93; claims.md:47 (russian-rare)): ACE's lyric encoder learns what each token sounds like from the songs it saw. A rare Russian piece was probably seen much less often than « the». This may be one reason why ACE sings English more safely *(guess)*.
- **LA1** (OVERREACH, latent.md:70-71): ACE's authors removed the loss that keeps the cloud wide for the last 100,000 steps, to get a sharper sound *(source)*. That is probably why the cloud is so thin *(inferred)*.
- **CO1** (OVERREACH, codes.md:3): It keeps the gist: mostly which notes, plus a rough trace of the words and the band. The fine sound is lost.
- **JU1** (MISATTRIBUTED, judges.md:38): from a list of 60 signs (Russian and Latin letters, space, apostrophe), or a blank. Also fix check_path.py.
- **JU12** (OVERREACH, judges.md:104): Between two settings of one guide the difference was 0.02 to 0.06; between two guide singers it was up to 0.39.

## score

### SC1: OVERREACH

> In our first slow blues 65 % of the singing time went to syllables longer than one second, and only 49 % of the words were understood. Three songs side by side, not a controlled test.

Where: `score.md:99; claims.md:33`

Passage and comparison: docs/research/2026-12-23-long-vowels-and-barks.md:28-35. The same table shows our JAZZ with even MORE long syllables (69 %, longest 4.0 s) and recall 0.81; modal 0 % and 0.95. The blues was also 60 bpm with 16 s lines; the doc says 'line too slow' and 'syllables too long' are not separated. 0.49 is the voice-only-guide K=3 recall.

Corrected: In our first slow blues 65 % of the singing time went to syllables longer than one second, and 49 % of the words were understood. But our jazz had even more long syllables (69 %) and kept 81 %. So long vowels may cost words, together with slow lines; we have not separated the two.

### SC2: GENEROUS

> ACE copies it from the guide and does not take it from the caption.

Where: `score.md:95; claims.md (swing-guide)`

Passage and comparison: docs/research/2026-12-21-electro-swing-acceptance.md:50-56 supports it for electro-swing (guide 1.5 -> covers 1.55-1.74; 'plain ACE', not a cover, caption only 0.98-1.07). docs/research/2026-12-22-ace-cover-input-math.md:218-226: in jazz a guide at 1.39 gave 1.08 (voice only), 1.15 (carved) and 1.36 (no bass).

Corrected: In electro-swing ACE copied the swing from the guide and did not take it from the caption. In jazz it depends on the band: a voice-only guide swung at 1.39 gave only 1.08.

### SC3: FAITHFUL

> Russian voice, notes below about E4, K = 0, 8 seeds | sung at pitch only 6-15 % of the time; with K = 2: 63-86 %

Where: `score.md (knob table)`

Passage and comparison: docs/research/2026-12-21-ace-ru-cover-noised-start.md:31-32.

### SC4: FAITHFUL

> the same guide at 60 or 90 bpm, 8 seeds | words recognised 51 % -> 74 %

Where: `score.md:93`

Passage and comparison: docs/research/2026-12-22-ace-cover-input-math.md:338-343 (0.509 -> 0.741). The song is the slow blues and the 90 bpm guide is the 60 bpm guide time-stretched; say "our slow blues".


## singer

### SG1: MISATTRIBUTED

> **One letter mattered too.** CHiAKi sang «флешки» with a soft l. We gave it the phonemes by hand, with a hard l. In the covers ... ACE copied the new pronunciation.

Where: `singer.md:107; claims.md:36 (singer-copied)`

Passage and comparison: The singer in this experiment was AWATA, not CHiAKi. docs/research/2026-12-23-long-vowels-and-barks.md:146 (phonemes `f ly e sh ky x`), :176-181 (cells v6hd/v6hsq). docs/research/2026-12-23-chiaki-guide-retest.md:23 and :74 say v6hd is the Awata take (`awata_s7` = `v6hd_s7`) and that CHiAKi came later, on the already-hard guide.

Corrected: Awata sang «флешки» with a soft l. We gave the singer hard-l phonemes and at the same time wrote «флэ́шки» in ACE's lyrics. In the new covers the start of the vowel moved from 2392-2555 Hz to 1165-2313 Hz.

### SG2: OVERREACH

> ACE copied the new pronunciation.

Where: `singer.md:107; claims.md:36`

Passage and comparison: Same doc, line 146-148: the fix changed TWO things: the singer got `f l e` AND ACE got the text «флэ́шки». The effect cannot be credited to the guide alone.

Corrected: The sound changed. We changed the guide and the lyric text together, so we do not know which of the two did it.

### SG3: OVERREACH

> | Singer: Awata or CHiAKi | Russian jazz | words 0.910 -> 0.932 ... | | English | words 0.859 -> 0.902 | ... So the singer matters, although nobody will hear it.

Where: `singer.md:101-105`

Passage and comparison: Numbers match docs/research/2026-12-23-chiaki-guide-retest.md:28-37 and the 12-24 table. But line 39 says 'Word differences between the voices are within seed noise (sign-flip p .38 and .49)'; English plain p .13 (softer p .03). Note starts .80 -> .70 is the real difference in jazz. '7.1 -> 6.3' is the jazz only (and lower is better).

Corrected: Add: 'In the Russian jazz the word differences are within seed noise. The clear difference is note starts.'

### SG4: FAITHFUL

> DiffSinger's authors call this **shallow diffusion** *(source)*: a simple network alone gives a blurry picture, and starting half-way saves time.

Where: `singer.md:76-78`

Passage and comparison: arXiv 2105.02446 (D/'diffsinger-pdf.txt': over-smoothing, shallow diffusion, speed-up and quality); docs/research/sources/2026-12-21-diffsinger-architecture/text/ds-bestpractices.txt:383-399. 'Half-way' is loose: we start at 30 % noise (Chiaki dsconfig `max_depth: 0.3`), and the authors also report better quality, not only speed. CHiAKi runs the OpenVPI rectified-flow version, not the paper's DDPM.

### SG5: FAITHFUL

> It starts at 30 % noise ... walks back in 20 steps.

Where: `singer.md:76`

Passage and comparison: Chiaki dsconfig.yaml `max_depth: 0.3`; OpenUtau prefs DiffSingerSteps 20; voicebank readme recommends Acoustic 20.

### SG6: MISATTRIBUTED

> Each network has its own loss, on recordings of a real singer *(source: DiffSinger's code and settings)*: **lengths, pitch, tension:** the difference from the recorded singer

Where: `singer.md:111-113`

Passage and comparison: Only the length (duration) predictor has a direct difference loss. Pitch and tension/breathiness are flow (rectified-flow) predictors: docs/research/sources/2026-12-20-conditioned-vocal/repos/DiffSinger/training/variance_task.py:180-200 (`RectifiedFlowLoss`), docs/research/sources/2026-12-21-diffsinger-architecture/text/ds-cfg-variance.txt:116 `diffusion_type: reflow`; CHiAKi uses continuous acceleration.

Corrected: Lengths: the difference from the recorded lengths. Pitch and tension: the same kind of flow loss as the acoustic network (walk from noise to the recorded curve).

### SG7: MISATTRIBUTED

> ... on recordings of a real singer (said of all five, the vocoder included)

Where: `singer.md:111`

Passage and comparison: DiffSinger code does not cover CHiAKi's vocoder. D/'chiaki-vocoder-notes.txt' (Data): VocalSet (many singers), NIT SONG070, the creator's own recordings, and mels rendered by the CHiAKi acoustic model.

Corrected: The voice networks learned from CHiAKi's recordings; the vocoder learned from several singers' recordings (see its notes).

### SG8: GENEROUS

> **acoustic network:** the flow loss ... plus 0.2 times the error of the rough picture. No vocoder and no ear is in this loss

Where: `singer.md:114`

Passage and comparison: docs/research/sources/2026-12-21-diffsinger-architecture/text/ds-cfg-acoustic.txt:113 `lambda_aux_mel_loss: 0.2`; training/acoustic_task.py:186-199. These are DiffSinger's DEFAULTS; CHiAKi's own acoustic training config is not in the voicebank.

Corrected: ... plus 0.2 times the error of the rough picture (DiffSinger's default; we have not seen CHiAKi's own settings).

### SG9: FAITHFUL

> **vocoder:** a judge network must not be able to tell the result from a recording, and the mel must match

Where: `singer.md:115`

Passage and comparison: arXiv 2010.05646; D/'chiaki-vocoder-training-config.txt' (`lab_aux_melloss: 45`, discriminators). CHiAKi's recipe has more losses (see LE3).

### SG10: FAITHFUL

> The vocoder gets the mel and the pitch. It builds a wave with that pitch and shapes it with small filters ... Each frame of 128 numbers becomes 512 samples.

Where: `singer.md:93`

Passage and comparison: D/'chiaki-vocoder-notes.txt': NSF-HiFiGAN (sine source driven by f0), mel+f0 to waveform, hop 512, 128 bins; upsample rates 8*8*2*2*2=512 in the training config.

### SG11: OVERREACH

> Training of the next network does not reach back into the one before. We use all five frozen.

Where: `singer.md:117`

Passage and comparison: docs/research/sources/2026-12-21-diffsinger-architecture/text/ds-bestpractices.txt:277-285: in DiffSinger the length, pitch and variance predictors can be trained in one variance model and then influence each other (the length predictor 'benefits from its downstream modules'). Whether CHiAKi's were trained together is not published. 'We use all five frozen' is true.

Corrected: The acoustic network and the vocoder were trained apart. The three small predictors may have been trained together; we do not know. We use all five frozen.


## latent

### LA1: OVERREACH

> the widths are about 0.0003 ... ACE's authors say why: for the last 100,000 training steps they removed the loss that keeps the cloud wide *(source)*.

Where: `latent.md:70-71`

Passage and comparison: arXiv 2602.00744 section 3.1 (D/'acestep15-pdf.txt'): 'in the final 100k steps, we eliminate the KL divergence penalty and increase the adversarial loss weight from 0.1 to 0.5. This strategy significantly sharpens acoustic textures'. They give this as a way to sharpen sound. They say nothing about posterior widths. The link is ours.

Corrected: ACE's authors removed the loss that keeps the cloud wide for the last 100,000 steps, to get a sharper sound *(source)*. That is probably why the cloud is so thin *(inferred)*.

### LA2: FAITHFUL

> Its inventors showed that networks with ordinary bends fail to continue a periodic pattern, and this one succeeds *(source)*.

Where: `latent.md:58`

Passage and comparison: arXiv 2006.08195 abstract (D/'snake-pdf.txt':25-31): ReLU, tanh, sigmoid 'all fail to learn to extrapolate simple periodic functions'; x + sin^2(x) does.

### LA3: GENEROUS

> $snake(x) = x + 1/beta sin^2(alpha x)$ ... Its inventors ...

Where: `latent.md:56-58`

Passage and comparison: The inventors' form is x + sin^2(ax)/a. The separate beta is the later 'snake-beta' of BigVGAN (arXiv 2206.04658), used by Stable Audio (arXiv 2404.10301: 'addition of a trainable beta parameter'); ComfyUI comfy/ldm/audio/autoencoder.py:43-47.

Corrected: Add: 'The version with its own beta is from a later audio vocoder, BigVGAN.'

### LA4: FAITHFUL

> A VAE does not give one value but a small cloud: a middle and a width. In training, a random point from the cloud is used, so that near points must sound alike.

Where: `latent.md:70`

Passage and comparison: arXiv 1312.6114 (reparameterisation). ACE and Stable Audio Open call their autoencoder variational.

### LA5: GENEROUS

> Three forces *(source: Stable Audio Open, which uses the same type of network; ACE's report confirms the judge and the cloud)* ... 3. The cloud must not be too thin or too far from zero. Very small weight.

Where: `latent.md:102-106`

Passage and comparison: arXiv 2407.14358 section 4.1: multi-resolution STFT, adversarial with feature matching, KL weight 1e-4. ACE (2602.00744 3.1) confirms adversarial and KL, but DROPS the KL term in its last 100k steps and gives no spectrum loss. Same type of network: ACE loads diffusers `AutoencoderOobleck` (docs/research/sources/2026-12-20-conditioned-vocal/repos/ACE-Step-1.5/acestep/core/generation/handler/init_service_loader_components.py:46-53).

Corrected: These are Stable Audio Open's three forces. ACE's report confirms the judge and the cloud, but ACE switched the cloud loss off at the end, and it does not list its spectrum losses.

### LA6: FAITHFUL

> The generator was trained later, on finished latents. So the generator never heard a sound. Its loss only compares latents.

Where: `latent.md:108`

Passage and comparison: docs/research/sources/2026-12-20-conditioned-vocal/repos/ACE-Step-1.5/acestep/models/turbo/modeling_acestep_v15_turbo.py:1755-1775 (MSE on latent flow); 2602.00744 4.1: the distillation judge also works in latent space. (The authors' data filtering did look at audio; the generator's losses do not.)


## codes

### CO1: OVERREACH

> It keeps roughly *what* is played and drops *how* it sounds.

Where: `codes.md:3`

Passage and comparison: Our own probe contradicts the second half: docs/research/2026-12-21-ace-direct-conditioning.md:70-72 'The other four digits are mix texture: voice, words, accompaniment, onsets' (the chapter says the same further down). ACE (2602.00744 3.3) says covers 're-synthesiz[e] timbre while retaining melodic skeletons'.

Corrected: It keeps the gist: mostly which notes, plus a rough trace of the words and the band. The fine sound is lost.

### CO2: FAITHFUL

> This method is called FSQ ... Each of the six numbers is rounded alone.

Where: `codes.md:44`

Passage and comparison: arXiv 2309.15505. ACE names FSQ (2602.00744 3.2). Our by-hand bounding is the "symmetry preserving" variant in vector_quantize_pytorch, not the formula of the FSQ paper.

### CO3: FAITHFUL

> First a soft squash, s·tanh(x/s), with s = 1.143 ... and 1.25 ... Then a limit to −1…1 (what ACE's authors do)

Where: `codes.md:52, 73`

Passage and comparison: vector_quantize_pytorch/residual_fsq.py (soft_clamp_input_value = 1 + 1/(L-1), bound_hard_clamp=True by default) and finite_scalar_quantization.py symmetry_preserving_bound; docs/research/sources/2026-12-20-conditioned-vocal/repos/ACE-Step-1.5/…modeling_acestep_v15_turbo.py:1199-1203. ComfyUI's second tanh: comfy/ldm/ace/ace_step15.py:794, 889-891.

### CO4: GENEROUS

> *In an LLM:* a code is exactly a token from a vocabulary of 64,000. That is the reason for codes: ACE's planner is a language model

Where: `codes.md:69`

Passage and comparison: 2602.00744 3.2: FSQ is there 'to bridge the continuous latent space with our discrete LM planner', 'serving as the structural Source Latent'; 3.3: covers and editing use the codes too.

Corrected: That is one reason for codes: the planner is a language model. The other: covers use them as the sketch of a song.

### CO5: FAITHFUL

> The same idea as the [CLS] token of BERT: an extra token whose job is to hold the summary.

Where: `codes.md:40`

Passage and comparison: arXiv 1810.04805 (D/'bert-pdf.txt'); ACE pooler: modeling_acestep_v15_turbo.py AttentionPooler (`special_token`, output `[:, 0, :]`).

### CO6: FAITHFUL

> Planner: ACE's own language model, which can write codes from a text.

Where: `codes.md:15`

Passage and comparison: 2602.00744 3.4 (Planner Mode: "specific structural blueprints and audio codes").

### CO7: FAITHFUL

> the planner, trained by the authors, loves 0 and 7 ... Silence should give code 35,847, a number ComfyUI itself uses for silence. The authors' rounding gives it in 99.3 %

Where: `codes.md:82`

Passage and comparison: docs/research/2026-12-24-comfyui-code-rounding.md:20-28; comfy/ldm/ace/ace_step15.py:1099 pads with 35847.

### CO8: FAITHFUL

> Three songs, 8 seeds: 94 -> 94, 89 -> 85, 91 -> 89 % words; notes 89 -> 91, 87 -> 80, 88 -> 91; buzz 7.3 -> 8.8, 7.8 -> 9.6, 7.0 -> 8.9 dB

Where: `codes.md (rounding table)`

Passage and comparison: Same doc, results table and "Buzz goes up" paragraph. The chapter does not say that ringing improved in both jazz songs (p .01 and .02); add if wanted.

### CO9: GENEROUS

> **But not the octave.** The digits repeat after 6 or 12 semitones. So the codes say "G", not "which G".

Where: `codes.md:103`

Passage and comparison: 2026-12-21-ace-direct-conditioning.md:66-70 and :92: digits repeat at 6 as well; they 'pin pitch class and half-octave, not register'. A repeat at 6 semitones means G can also look like C#.

Corrected: So the codes pin the note only up to a shift of 6 or 12 semitones: they do not say which octave, and sometimes not which half of it.

### CO10: GENEROUS

> At 0.5 the words fell apart in an early test. We keep 1.0.

Where: `codes.md:123`

Passage and comparison: 2026-12-21-ace-steered-pipeline.md:91. Condition missing: these runs had no noised start (K = 0); exp_output/final_v3/report.md found 0.70-1.0 no different (parameters inventory, cover_strength).

Corrected: At 0.5 the words fell apart in an early test without a guide in the start.

### CO11: FAITHFUL

> the straight-through estimator: on the way back, pretend the rounding was not there.

Where: `codes.md:127`

Passage and comparison: arXiv 1308.3432; FSQ paper uses it (2309.15505); vector_quantize_pytorch `round_ste`/`floor_ste`.


## words

### WO1: GENEROUS

> The tokenizer belongs to Qwen3, a language model. / passes all layers of Qwen3-0.6B

Where: `words.md:34-67`

Passage and comparison: ACE's code loads **Qwen3-Embedding-0.6B** (docs/research/sources/2026-12-20-conditioned-vocal/repos/ACE-Step-1.5/acestep/core/generation/handler/init_service_loader_components.py:90; model_downloader.py:310), a version of Qwen3-0.6B trained further to make embeddings (arXiv 2506.05176; D/'qwen3-embedding-06b-card.txt'). The report says only 'Qwen3-0.6B'. We did not compare the weights inside ComfyUI's checkpoint.

Corrected: The tokenizer and the model are Qwen3-Embedding-0.6B: a Qwen3 language model trained further to turn text into vectors.

### WO2: FAITHFUL

> Only Qwen3's embedding table is used for the lyrics, not its 28 layers.

Where: `words.md:57; claims.md:46`

Passage and comparison: docs/research/sources/2026-12-20-conditioned-vocal/repos/ACE-Step-1.5/acestep/core/generation/handler/conditioning_embed.py:76-79 (`text_encoder.embed_tokens`); comfy/text_encoders/ace15.py (`layer: [0]`). 28 layers: arXiv 2505.09388 table. Add the authors' file to the claim row.

### WO3: FAITHFUL

> ACE's own lyric encoder starts: 8 layers of self-attention

Where: `words.md:59`

Passage and comparison: docs/research/sources/2026-12-20-conditioned-vocal/repos/ACE-Step-1.5/acestep/models/common/configuration_acestep_v15.py:173; 2602.00744 3.2.

### WO4: FAITHFUL

> The generator evens this out before attention, by bringing keys to a standard length.

Where: `words.md:73`

Passage and comparison: docs/research/sources/2026-12-20-conditioned-vocal/repos/ACE-Step-1.5/…modeling_acestep_v15_turbo.py:287-288, 323-341 (`k_norm` RMSNorm).

### WO5: GENEROUS

> In ACE's training the loss reaches the lyric encoder: loss → generator → keys and content of the seven reading heads → lyric encoder.

Where: `words.md:91`

Passage and comparison: modeling_acestep_v15_turbo.py:1701-1776: one MSE flow loss, and the lyric encoder is inside the model. The push goes through ALL cross-attention heads, not only the seven.

Corrected: loss → generator → keys and content of the cross-attention heads (the seven reading heads among them) → lyric encoder.

### WO6: GENEROUS

> Qwen3 was taken ready-made; whether ACE's authors trained it further, their report does not say.

Where: `words.md:91`

Passage and comparison: The report is silent, but the released code is not: the text encoder is outside the model, its outputs are computed beforehand with no gradient (docs/research/sources/2026-12-20-conditioned-vocal/repos/ACE-Step-1.5/acestep/training/dataset_builder_modules/preprocess_lyrics.py:24; training takes `text_hidden_states`, `lyric_hidden_states` as inputs).

Corrected: ACE's released code uses it frozen, as Qwen published it. Their report does not say whether the first training did the same.

### WO7: OVERREACH

> the embedding table: only the rows of tokens that occur get a gradient. A rare piece like « фл» gets few lessons in a whole training run, « the» gets millions. This may be one reason why ACE sings English more safely than Russian *(inferred)*.

Where: `words.md:93; claims.md:47 (russian-rare)`

Passage and comparison: The embedding table is Qwen's, not a trained part of ACE (WO6): nothing shows ACE's training ever changed it. No source gives counts of these tokens in ACE's data. The lessons land in ACE's input matrix and lyric encoder.

Corrected: ACE's lyric encoder learns what each token sounds like from the songs it saw. A rare Russian piece was probably seen much less often than « the». This may be one reason why ACE sings English more safely *(guess)*.

### WO8: FAITHFUL

> For Chinese and some other scripts the authors turned half of the lyrics into sound spelling during training, to share lessons between languages. They name Chinese, Japanese and Thai as examples, not Russian *(source)*.

Where: `words.md:93-94`

Passage and comparison: 2602.00744 2.3: 'For non-Roman scripts (e.g., Chinese, Japanese, Thai) ... converting 50% of lyrics into phonemic representations ... share phonological representations across languages'. Add one sentence: Cyrillic is also a non-Roman script, so Russian may be included; the report does not say.

### WO9: OVERREACH

> | Latin spelling for single words | ACE learned sound spelling for other scripts | small | idea, untested |

Where: `words.md:101`

Passage and comparison: Not untested: 2026-12-21 stress study (exp_output/ace_stress/report.md, text-to-music, Russian, 15 seeds): Latin with acute helped stress (0.65) but cut recall to 0.40; 'Never feed ACE ... romanised Russian'. Only untested for a single word inside a cover.

Corrected: | Latin spelling for one word | whole lines in Latin lost many words in text-to-music; one word inside a cover is untested | small | weak idea |


## judges

### JU1: MISATTRIBUTED

> from a list of 59 letters and signs, or a **blank**

Where: `judges.md:38`

Passage and comparison: The v4_ctc raw head has 61 classes: 60 symbols (space, apostrophe, 26 Latin, 32 Russian) plus the blank (checkpoint ~/.cache/gigaam/v4_ctc.ckpt `cfg.heads.raw.num_classes: 61`; exp_output/number_guide/chiA_s6/judges.json `vocab: 60`). scripts/number_guide/check_path.py:43 subtracts 1 by mistake, so the checker passed it.

Corrected: from a list of 60 signs (Russian and Latin letters, space, apostrophe), or a blank. Also fix check_path.py.

### JU2: FAITHFUL

> GigaAM ... writes one symbol every 40 ms

Where: `judges.md:38`

Passage and comparison: Measured (ctc_hop_s 0.04). Source note: the version used is **GigaAM v4_ctc** (Zapformer, HuBERT-style pretraining, D/'gigaam-v4-readme.txt':54-61). The saved paper arXiv 2506.01192 describes v2 (Conformer). It must not be cited for v4.

### JU3: NO SOURCE FOUND

> The recogniser waits until it is sure.

Where: `judges.md:51`

Passage and comparison: No saved source; CTC models do emit late, but our note does not test why.

Corrected: The letters come later than the sounds. This is usual for this kind of recogniser *(inferred)*.

### JU4: NO SOURCE FOUND

> It cannot tell us whether ACE sang «флешки» or «флэшки», because it learned that people *write* флешки.

Where: `judges.md:62`

Passage and comparison: Reasonable reading of the loss table; nothing about GigaAM training text is published for this.

Corrected: It cannot tell us ... probably because it learned that people write флешки *(inferred)*.

### JU5: GENEROUS

> a recogniser has a language model's habit inside: it bends unclear sound towards likely words.

Where: `judges.md:66`

Passage and comparison: True by design for Whisper (arXiv 2212.04356: 'our decoder is an audio-conditional language model'). For GigaAM CTC the pull is weak: scripts/music_eval/asr.py: 'CTC: acoustic, weak language prior, so it does not invent fluent text'.

Corrected: Whisper has a language model inside; GigaAM has a much weaker habit of the same kind.

### JU6: OVERREACH

> That is why two recognisers judge every take.

Where: `judges.md:66`

Passage and comparison: scripts/music_eval/evaluate.py:35: Russian uses GigaAM and Whisper; English uses Whisper only.

Corrected: That is why two recognisers judge every Russian take. English takes have only Whisper.

### JU7: GENEROUS

> A small network (CREPE) reads the pitch 100 times a second.

Where: `judges.md:70`

Passage and comparison: arXiv 1802.06182; scripts/music_eval/pitch.py uses torchcrepe `model="full"`, the LARGEST variant.

Corrected: A network (CREPE) reads the pitch 100 times a second.

### JU8: FAITHFUL

> The pitch program adds a little random noise on purpose, up to 0.2 semitones, to hide its coarse steps.

Where: `judges.md:84`

Passage and comparison: torchcrepe/convert.py:16-17 and :51-57 ('Trade quantization error for noise', triangular, ±20 cents). It is the torchcrepe program, not the CREPE paper.

### JU9: OVERREACH

> Swing and slides cost points that no listener would take off.

Where: `judges.md:86`

Passage and comparison: Not tested. The nearest document gives another cause: 2026-12-21-electro-swing-acceptance.md:40-43: the guide itself reads kappa only 0.52-0.56 on a narrow, repetitive melody.

Corrected: Our good songs fail it. The cause is not clear: swing, slides or a narrow tune may all cost points *(guess)*.

### JU10: FAITHFUL

> It learned from 2,399 songs rated by 16 trained musicians *(source)*.

Where: `judges.md:102`

Passage and comparison: arXiv 2505.10793: '2,399 songs ... 16 expert raters with formal musical education'; each song rated by 4 of them; their benchmark trains on 2,199. Gives five marks 1-5 ✓.

### JU11: GENEROUS

> SongEval may be used for non-commercial work only

Where: `judges.md:106`

Passage and comparison: The local clone's README says CC BY-NC-SA 4.0 (/home/newub/w/SongEval/README.md:5, 73-74), but its LICENSE file is Apache 2.0. The sources disagree.

Corrected: SongEval's README says non-commercial use only (its LICENSE file says otherwise), so we treat it as non-commercial.

### JU12: OVERREACH

> When two versions were both fine, the difference was 0.02 to 0.06

Where: `judges.md:104`

Passage and comparison: 0.02-0.06 holds for the sampler and rounding tests only. docs/research/2026-12-23-chiaki-guide-retest.md:36: Awata 3.72 against CHiAKi 4.11 in Russian jazz (Kirill liked takes of both), English 4.00 against 4.16.

Corrected: Between two settings of one guide the difference was 0.02 to 0.06; between two guide singers it was up to 0.39.

### JU13: GENEROUS

> in one test the picked take of 8 had recall 0.92, the average take 0.84.

Where: `judges.md:110 (also learning.md, Best of N)`

Passage and comparison: docs/research/2026-12-20-ace-lyric-coverage.md:19-20: plain text-to-music (not covers), pick made by ACE's own lyric score, recall by Whisper. It is the first of four songs (also 0.75/0.62, 0.77/0.49, 0.90/0.75). The judges chapter does not say who picked.

Corrected: In one test on songs made from text alone, ACE's own word score picked 1 of 8: Whisper found 92 % of the words, against 84 % for the average take.


## learning

### LE1: MISATTRIBUTED

> | Guide singer: length, pitch, tension | do what the recorded singer did | difference, squared or similar *(source)* |

Where: `learning.md:41`

Passage and comparison: Same as SG6.

Corrected: | lengths | ... | difference *(source)* |  and  | pitch, tension | walk from noise to the recorded curve | flow loss *(source)* |

### LE2: GENEROUS

> acoustic network: flow loss + 0.2 · error of the rough picture *(source)*

Where: `learning.md:42`

Passage and comparison: Same as SG8: DiffSinger default.

Corrected: Add '(DiffSinger default)'.

### LE3: MISATTRIBUTED

> fool a judge + 2 · judge's features + 45 · mel difference *(source: HiFi-GAN; CHiAKi's own settings are not published)*

Where: `learning.md:43`

Passage and comparison: FALSE: CHiAKi's vocoder publishes its recipe: github.com/chiakich/chiaki-vocoder NOTES.md and finetune/training_config.yaml (saved: D/'chiaki-vocoder-notes.txt', D/'chiaki-vocoder-training-config.txt'). Mel weight 45 (`lab_aux_melloss: 45`), plus STFT loss, extra judges (multi-resolution, CQT), hand-made harmonic/breath losses, and a last stage that learns from its own previous version. The modified code for some losses is not published. The voicebank ships 2026.12.1; the saved config is 12.2's last stage.

Corrected: fool several judges + mel difference (weight 45) + extra sound losses *(source: the CHiAKi vocoder's own notes)*. The 2 · judge's features is HiFi-GAN's weight.

### LE4: FAITHFUL

> The HiFi-GAN form: judge gives 0.3, loss (0.3 − 1)² ... recordings (1) from copies (0)

Where: `learning.md (A judge as a teacher)`

Passage and comparison: arXiv 2010.05646, eq. 1-2 (least-squares GAN).

### LE5: GENEROUS

> | Encoder and decoder | give the sound back | spectrum + fool a judge + thin cloud *(source)* |

Where: `learning.md:44`

Passage and comparison: Same as LA5: spectrum loss is Stable Audio Open's; ACE removes the cloud loss at the end.

Corrected: ... *(source: Stable Audio Open; ACE's report for the judge and the cloud)*

### LE6: FAITHFUL

> | Generator | walk from noise to the song | flow loss, then distillation *(source)* |

Where: `learning.md:46`

Passage and comparison: 2602.00744 section 4; modeling code training_losses. Reward learning exists for other ACE variants, not ours.

### LE7: FAITHFUL

> | Recogniser | write the right letters | CTC *(source)* |, sound and text without saying when each letter comes

Where: `learning.md:47, 66`

Passage and comparison: D/'gigaam-v4-readme.txt':54 (fine-tuned with CTC); Graves et al. 2006 (D/'ctc-graves-2006-pdf.txt'). The by-hand sum 0.80 is correct. Before CTC, v4 was pretrained without text (HuBERT-style).

### LE8: GENEROUS

> | Taste model | give the marks people gave | difference to the marks *(source)* |

Where: `learning.md:48`

Passage and comparison: 2505.10793 says the predictors 'regress aesthetic ratings'; it does not publish the loss of the released model.

Corrected: | ... | predict the marks *(source)*; the exact loss is not given |

### LE9: FAITHFUL

> The straight-through estimator says: round on the way forward, and on the way back act as if you had not.

Where: `learning.md:78`

Passage and comparison: arXiv 1308.3432; 2309.15505.

### LE10: NO SOURCE FOUND

> The risk is known from images: the push finds changes that please the judge and not the ear.

Where: `learning.md:119; claims.md:53 (fool-judge)`

Passage and comparison: The chapter has no source. Found and saved a better one, about speech itself: Carlini & Wagner, arXiv 1801.01944 (D/'audio-adversarial-asr-abs.txt'): for a recogniser (DeepSpeech) they make audio over 99.9 % similar that is transcribed as any chosen phrase. With it the sentence is FAITHFUL.

Corrected: The risk is known: a push can make a speech recogniser read any words from sound that hardly changed *(source)*.

### LE11: FAITHFUL

> Reward for word attention, as ACE's authors describe | our model did not get that lesson | their scoring code is public

Where: `learning.md:153`

Passage and comparison: 2602.00744 4.2 (AAS reward); D/'hf-ace-step-15-card.txt' table: acestep-v15-turbo RL ❌; docs/research/sources/2026-12-20-conditioned-vocal/repos/ACE-Step-1.5/acestep/core/scoring/dit_score.py.


## README

### RE1: OVERREACH

> **Most of the song is settled at the first of five steps.** What the guide says there decides nearly everything.

Where: `README.md:37`

Passage and comparison: docs/number-guide/findings.md 'Most of the song is decided at the first step': the first guess is 0.935 like its own end but only 0.63-0.64 like other seeds, 'so this is about the take, not only about the shared guide'. Measured on four seeds of one song.

Corrected: Most of a take is settled at the first of five steps, by the guide and the seed together. So the best place to improve a song is before and at that step.

### RE2: FAITHFUL

> The authors' per-step correction (DCW) | they switch it on for our model, ComfyUI lacks it

Where: `README.md:50`

Passage and comparison: docs/research/sources/2026-12-20-conditioned-vocal/repos/ACE-Step-1.5/…modeling_acestep_v15_turbo.py:1887 (`dcw_enabled: bool = True`), inference.py:159-166; no `dcw` code in ComfyUI/comfy.

### RE3: FAITHFUL

> No part was trained for our goal. Each network had its own school.

Where: `README.md:38`

Passage and comparison: See the training sources in singer, latent, learning.

## mix and claims

The mix chapter has no *(source)* statement and no claim about how a network was trained. Its document numbers were checked: cymbal drums 16.4 dB, 9 % and 82 % words, the five-row guide table (9/1.45, 64/1.26, 65/1.15, 71/1.36, 82/1.08; K = 3, 8 seeds, old jazz) and 8 of 8 against 0 of 8 dropouts all match `2026-12-22-ace-cover-input-math.md:198-230` and `2026-12-23-long-vowels-and-barks.md:74-80`.

One data point to look at (not rated as a citation): `mix.md:105` and claim `cymbal` say the covers keep no more of the steady tones than control frequencies. In `exp_output/number_guide/mix/cymbal.json` this holds at 3150, 5370, 6829 and 8121 Hz, but at 4409 Hz the covers stand 4-7 dB above their surroundings against about -3 to +1 dB at the control (jazz 6.8 / -0.7, English 6.1 / -1.7; guide 11.8). Safer wording: "The three highest tones do not survive."

"Claims of the other chapters" table: change rows `long-vowels` (SC1), `singer-copied` (SG1, SG2: Awata, two changes at once), `russian-rare` (WO7), `cymbal` (above), `swing-guide` (SC2), `fool-judge` (LE10: the source is about speech, not images). The other rows state condition and status correctly; `bass-swing` could add that the same doc says the probe "may be reading ACE's own bass".

## Not rated

General background with no saved source and not about how one of our networks was trained: LLM tokenizers are lossless and LLMs are bad at counting letters; a chatbot learns first to predict and then from rewards; a spectrum loss alone sounds dull (mentioned in LA5). Keep as background or mark *(inferred)*.

## Fetch notes

Saved today into `docs/research/sources/2026-12-24-number-guide/`: chiaki-vocoder-training-config, chiaki-vocoder-notes, bert-pdf, audio-adversarial-asr-abs, gigaam-v4-readme, qwen3-embedding-06b-card, ctc-graves-2006-pdf, bigvgan-2206-04658-abs. All HTTP 200. **Wrong fetch:** slug `bigvgan-abs` (arXiv 2206.04825) is an unrelated algebraic-geometry paper (my wrong number); do not cite it, delete it if unwanted.