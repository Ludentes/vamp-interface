import collections,re
D='docs/research/sources/2026-12-24-number-guide/text/'
S='docs/research/sources/2026-12-21-diffsinger-architecture/text/'
A='docs/research/sources/2026-12-20-conditioned-vocal/repos/ACE-Step-1.5/'
F,G,M,O,N='FAITHFUL','GENEROUS','MISATTRIBUTED','OVERREACH','NO SOURCE FOUND'
R=[]
def c(ch,id,rating,quote,where,evidence,fix=None): R.append((ch,id,rating,quote,where,evidence,fix))

# score
c('score','SC1',O,'In our first slow blues 65 % of the singing time went to syllables longer than one second, and only 49 % of the words were understood. Three songs side by side, not a controlled test.','score.md:99; claims.md:33',
 "docs/research/2026-12-23-long-vowels-and-barks.md:28-35. The same table shows our JAZZ with even MORE long syllables (69 %, longest 4.0 s) and recall 0.81; modal 0 % and 0.95. The blues was also 60 bpm with 16 s lines; the doc says 'line too slow' and 'syllables too long' are not separated. 0.49 is the voice-only-guide K=3 recall.",
 "In our first slow blues 65 % of the singing time went to syllables longer than one second, and 49 % of the words were understood. But our jazz had even more long syllables (69 %) and kept 81 %. So long vowels may cost words, together with slow lines; we have not separated the two.")
c('score','SC2',G,'ACE copies it from the guide and does not take it from the caption.','score.md:95; claims.md (swing-guide)',
 "docs/research/2026-12-21-electro-swing-acceptance.md:50-56 supports it for electro-swing (guide 1.5 -> covers 1.55-1.74; 'plain ACE', not a cover, caption only 0.98-1.07). docs/research/2026-12-22-ace-cover-input-math.md:218-226: in jazz a guide at 1.39 gave 1.08 (voice only), 1.15 (carved) and 1.36 (no bass).",
 "In electro-swing ACE copied the swing from the guide and did not take it from the caption. In jazz it depends on the band: a voice-only guide swung at 1.39 gave only 1.08.")
c('score','SC3',F,'Russian voice, notes below about E4, K = 0, 8 seeds | sung at pitch only 6-15 % of the time; with K = 2: 63-86 %','score.md (knob table)','docs/research/2026-12-21-ace-ru-cover-noised-start.md:31-32.')
c('score','SC4',F,'the same guide at 60 or 90 bpm, 8 seeds | words recognised 51 % -> 74 %','score.md:93',
 'docs/research/2026-12-22-ace-cover-input-math.md:338-343 (0.509 -> 0.741). The song is the slow blues and the 90 bpm guide is the 60 bpm guide time-stretched; say "our slow blues".')

# singer
c('singer','SG1',M,'**One letter mattered too.** CHiAKi sang «флешки» with a soft l. We gave it the phonemes by hand, with a hard l. In the covers ... ACE copied the new pronunciation.','singer.md:107; claims.md:36 (singer-copied)',
 "The singer in this experiment was AWATA, not CHiAKi. docs/research/2026-12-23-long-vowels-and-barks.md:146 (phonemes `f ly e sh ky x`), :176-181 (cells v6hd/v6hsq). docs/research/2026-12-23-chiaki-guide-retest.md:23 and :74 say v6hd is the Awata take (`awata_s7` = `v6hd_s7`) and that CHiAKi came later, on the already-hard guide.",
 "Awata sang «флешки» with a soft l. We gave the singer hard-l phonemes and at the same time wrote «флэ́шки» in ACE's lyrics. In the new covers the start of the vowel moved from 2392-2555 Hz to 1165-2313 Hz.")
c('singer','SG2',O,'ACE copied the new pronunciation.','singer.md:107; claims.md:36',
 "Same doc, line 146-148: the fix changed TWO things: the singer got `f l e` AND ACE got the text «флэ́шки». The effect cannot be credited to the guide alone.",
 "The sound changed. We changed the guide and the lyric text together, so we do not know which of the two did it.")
c('singer','SG3',O,'| Singer: Awata or CHiAKi | Russian jazz | words 0.910 -> 0.932 ... | | English | words 0.859 -> 0.902 | ... So the singer matters, although nobody will hear it.','singer.md:101-105',
 "Numbers match docs/research/2026-12-23-chiaki-guide-retest.md:28-37 and the 12-24 table. But line 39 says 'Word differences between the voices are within seed noise (sign-flip p .38 and .49)'; English plain p .13 (softer p .03). Note starts .80 -> .70 is the real difference in jazz. '7.1 -> 6.3' is the jazz only (and lower is better).",
 "Add: 'In the Russian jazz the word differences are within seed noise. The clear difference is note starts.'")
c('singer','SG4',F,'DiffSinger\'s authors call this **shallow diffusion** *(source)*: a simple network alone gives a blurry picture, and starting half-way saves time.','singer.md:76-78',
 "arXiv 2105.02446 (D+'diffsinger-pdf.txt': over-smoothing, shallow diffusion, speed-up and quality); "+S+"ds-bestpractices.txt:383-399. 'Half-way' is loose: we start at 30 % noise (Chiaki dsconfig `max_depth: 0.3`), and the authors also report better quality, not only speed. CHiAKi runs the OpenVPI rectified-flow version, not the paper's DDPM.")
c('singer','SG5',F,'It starts at 30 % noise ... walks back in 20 steps.','singer.md:76','Chiaki dsconfig.yaml `max_depth: 0.3`; OpenUtau prefs DiffSingerSteps 20; voicebank readme recommends Acoustic 20.')
c('singer','SG6',M,'Each network has its own loss, on recordings of a real singer *(source: DiffSinger\'s code and settings)*: **lengths, pitch, tension:** the difference from the recorded singer','singer.md:111-113',
 "Only the length (duration) predictor has a direct difference loss. Pitch and tension/breathiness are flow (rectified-flow) predictors: docs/research/sources/2026-12-20-conditioned-vocal/repos/DiffSinger/training/variance_task.py:180-200 (`RectifiedFlowLoss`), "+S+"ds-cfg-variance.txt:116 `diffusion_type: reflow`; CHiAKi uses continuous acceleration.",
 "Lengths: the difference from the recorded lengths. Pitch and tension: the same kind of flow loss as the acoustic network (walk from noise to the recorded curve).")
c('singer','SG7',M,'... on recordings of a real singer (said of all five, the vocoder included)','singer.md:111',
 "DiffSinger code does not cover CHiAKi's vocoder. D+'chiaki-vocoder-notes.txt' (Data): VocalSet (many singers), NIT SONG070, the creator's own recordings, and mels rendered by the CHiAKi acoustic model.",
 "The voice networks learned from CHiAKi's recordings; the vocoder learned from several singers' recordings (see its notes).")
c('singer','SG8',G,'**acoustic network:** the flow loss ... plus 0.2 times the error of the rough picture. No vocoder and no ear is in this loss','singer.md:114',
 S+"ds-cfg-acoustic.txt:113 `lambda_aux_mel_loss: 0.2`; training/acoustic_task.py:186-199. These are DiffSinger's DEFAULTS; CHiAKi's own acoustic training config is not in the voicebank.",
 "... plus 0.2 times the error of the rough picture (DiffSinger's default; we have not seen CHiAKi's own settings).")
c('singer','SG9',F,'**vocoder:** a judge network must not be able to tell the result from a recording, and the mel must match','singer.md:115',
 "arXiv 2010.05646; D+'chiaki-vocoder-training-config.txt' (`lab_aux_melloss: 45`, discriminators). CHiAKi's recipe has more losses (see LE3).")
c('singer','SG10',F,'The vocoder gets the mel and the pitch. It builds a wave with that pitch and shapes it with small filters ... Each frame of 128 numbers becomes 512 samples.','singer.md:93',
 "D+'chiaki-vocoder-notes.txt': NSF-HiFiGAN (sine source driven by f0), mel+f0 to waveform, hop 512, 128 bins; upsample rates 8*8*2*2*2=512 in the training config.")
c('singer','SG11',O,'Training of the next network does not reach back into the one before. We use all five frozen.','singer.md:117',
 S+"ds-bestpractices.txt:277-285: in DiffSinger the length, pitch and variance predictors can be trained in one variance model and then influence each other (the length predictor 'benefits from its downstream modules'). Whether CHiAKi's were trained together is not published. 'We use all five frozen' is true.",
 "The acoustic network and the vocoder were trained apart. The three small predictors may have been trained together; we do not know. We use all five frozen.")

# latent
c('latent','LA1',O,'the widths are about 0.0003 ... ACE\'s authors say why: for the last 100,000 training steps they removed the loss that keeps the cloud wide *(source)*.','latent.md:70-71',
 "arXiv 2602.00744 section 3.1 (D+'acestep15-pdf.txt'): 'in the final 100k steps, we eliminate the KL divergence penalty and increase the adversarial loss weight from 0.1 to 0.5. This strategy significantly sharpens acoustic textures'. They give this as a way to sharpen sound. They say nothing about posterior widths. The link is ours.",
 "ACE's authors removed the loss that keeps the cloud wide for the last 100,000 steps, to get a sharper sound *(source)*. That is probably why the cloud is so thin *(inferred)*.")
c('latent','LA2',F,'Its inventors showed that networks with ordinary bends fail to continue a periodic pattern, and this one succeeds *(source)*.','latent.md:58',
 "arXiv 2006.08195 abstract (D+'snake-pdf.txt':25-31): ReLU, tanh, sigmoid 'all fail to learn to extrapolate simple periodic functions'; x + sin^2(x) does.")
c('latent','LA3',G,'$snake(x) = x + 1/beta sin^2(alpha x)$ ... Its inventors ...','latent.md:56-58',
 "The inventors' form is x + sin^2(ax)/a. The separate beta is the later 'snake-beta' of BigVGAN (arXiv 2206.04658), used by Stable Audio (arXiv 2404.10301: 'addition of a trainable beta parameter'); ComfyUI comfy/ldm/audio/autoencoder.py:43-47.",
 "Add: 'The version with its own beta is from a later audio vocoder, BigVGAN.'")
c('latent','LA4',F,'A VAE does not give one value but a small cloud: a middle and a width. In training, a random point from the cloud is used, so that near points must sound alike.','latent.md:70','arXiv 1312.6114 (reparameterisation). ACE and Stable Audio Open call their autoencoder variational.')
c('latent','LA5',G,'Three forces *(source: Stable Audio Open, which uses the same type of network; ACE\'s report confirms the judge and the cloud)* ... 3. The cloud must not be too thin or too far from zero. Very small weight.','latent.md:102-106',
 "arXiv 2407.14358 section 4.1: multi-resolution STFT, adversarial with feature matching, KL weight 1e-4. ACE (2602.00744 3.1) confirms adversarial and KL, but DROPS the KL term in its last 100k steps and gives no spectrum loss. Same type of network: ACE loads diffusers `AutoencoderOobleck` ("+A+"acestep/core/generation/handler/init_service_loader_components.py:46-53).",
 "These are Stable Audio Open's three forces. ACE's report confirms the judge and the cloud, but ACE switched the cloud loss off at the end, and it does not list its spectrum losses.")
c('latent','LA6',F,'The generator was trained later, on finished latents. So the generator never heard a sound. Its loss only compares latents.','latent.md:108',
 A+"acestep/models/turbo/modeling_acestep_v15_turbo.py:1755-1775 (MSE on latent flow); 2602.00744 4.1: the distillation judge also works in latent space. (The authors' data filtering did look at audio; the generator's losses do not.)")

# codes
c('codes','CO1',O,'It keeps roughly *what* is played and drops *how* it sounds.','codes.md:3',
 "Our own probe contradicts the second half: docs/research/2026-12-21-ace-direct-conditioning.md:70-72 'The other four digits are mix texture: voice, words, accompaniment, onsets' (the chapter says the same further down). ACE (2602.00744 3.3) says covers 're-synthesiz[e] timbre while retaining melodic skeletons'.",
 "It keeps the gist: mostly which notes, plus a rough trace of the words and the band. The fine sound is lost.")
c('codes','CO2',F,'This method is called FSQ ... Each of the six numbers is rounded alone.','codes.md:44','arXiv 2309.15505. ACE names FSQ (2602.00744 3.2). Our by-hand bounding is the "symmetry preserving" variant in vector_quantize_pytorch, not the formula of the FSQ paper.')
c('codes','CO3',F,'First a soft squash, s·tanh(x/s), with s = 1.143 ... and 1.25 ... Then a limit to −1…1 (what ACE\'s authors do)','codes.md:52, 73',
 "vector_quantize_pytorch/residual_fsq.py (soft_clamp_input_value = 1 + 1/(L-1), bound_hard_clamp=True by default) and finite_scalar_quantization.py symmetry_preserving_bound; "+A+"…modeling_acestep_v15_turbo.py:1199-1203. ComfyUI's second tanh: comfy/ldm/ace/ace_step15.py:794, 889-891.")
c('codes','CO4',G,'*In an LLM:* a code is exactly a token from a vocabulary of 64,000. That is the reason for codes: ACE\'s planner is a language model','codes.md:69',
 "2602.00744 3.2: FSQ is there 'to bridge the continuous latent space with our discrete LM planner', 'serving as the structural Source Latent'; 3.3: covers and editing use the codes too.",
 "That is one reason for codes: the planner is a language model. The other: covers use them as the sketch of a song.")
c('codes','CO5',F,'The same idea as the [CLS] token of BERT: an extra token whose job is to hold the summary.','codes.md:40',
 "arXiv 1810.04805 (D+'bert-pdf.txt'); ACE pooler: modeling_acestep_v15_turbo.py AttentionPooler (`special_token`, output `[:, 0, :]`).")
c('codes','CO6',F,'Planner: ACE\'s own language model, which can write codes from a text.','codes.md:15','2602.00744 3.4 (Planner Mode: "specific structural blueprints and audio codes").')
c('codes','CO7',F,'the planner, trained by the authors, loves 0 and 7 ... Silence should give code 35,847, a number ComfyUI itself uses for silence. The authors\' rounding gives it in 99.3 %','codes.md:82',
 "docs/research/2026-12-24-comfyui-code-rounding.md:20-28; comfy/ldm/ace/ace_step15.py:1099 pads with 35847.")
c('codes','CO8',F,'Three songs, 8 seeds: 94 -> 94, 89 -> 85, 91 -> 89 % words; notes 89 -> 91, 87 -> 80, 88 -> 91; buzz 7.3 -> 8.8, 7.8 -> 9.6, 7.0 -> 8.9 dB','codes.md (rounding table)','Same doc, results table and "Buzz goes up" paragraph. The chapter does not say that ringing improved in both jazz songs (p .01 and .02); add if wanted.')
c('codes','CO9',G,'**But not the octave.** The digits repeat after 6 or 12 semitones. So the codes say "G", not "which G".','codes.md:103',
 "2026-12-21-ace-direct-conditioning.md:66-70 and :92: digits repeat at 6 as well; they 'pin pitch class and half-octave, not register'. A repeat at 6 semitones means G can also look like C#.",
 "So the codes pin the note only up to a shift of 6 or 12 semitones: they do not say which octave, and sometimes not which half of it.")
c('codes','CO10',G,'At 0.5 the words fell apart in an early test. We keep 1.0.','codes.md:123',
 "2026-12-21-ace-steered-pipeline.md:91. Condition missing: these runs had no noised start (K = 0); exp_output/final_v3/report.md found 0.70-1.0 no different (parameters inventory, cover_strength).",
 "At 0.5 the words fell apart in an early test without a guide in the start.")
c('codes','CO11',F,'the straight-through estimator: on the way back, pretend the rounding was not there.','codes.md:127','arXiv 1308.3432; FSQ paper uses it (2309.15505); vector_quantize_pytorch `round_ste`/`floor_ste`.')

# words
c('words','WO1',G,'The tokenizer belongs to Qwen3, a language model. / passes all layers of Qwen3-0.6B','words.md:34-67',
 "ACE's code loads **Qwen3-Embedding-0.6B** ("+A+"acestep/core/generation/handler/init_service_loader_components.py:90; model_downloader.py:310), a version of Qwen3-0.6B trained further to make embeddings (arXiv 2506.05176; D+'qwen3-embedding-06b-card.txt'). The report says only 'Qwen3-0.6B'. We did not compare the weights inside ComfyUI's checkpoint.",
 "The tokenizer and the model are Qwen3-Embedding-0.6B: a Qwen3 language model trained further to turn text into vectors.")
c('words','WO2',F,'Only Qwen3\'s embedding table is used for the lyrics, not its 28 layers.','words.md:57; claims.md:46',
 A+"acestep/core/generation/handler/conditioning_embed.py:76-79 (`text_encoder.embed_tokens`); comfy/text_encoders/ace15.py (`layer: [0]`). 28 layers: arXiv 2505.09388 table. Add the authors' file to the claim row.")
c('words','WO3',F,'ACE\'s own lyric encoder starts: 8 layers of self-attention','words.md:59',A+"acestep/models/common/configuration_acestep_v15.py:173; 2602.00744 3.2.")
c('words','WO4',F,'The generator evens this out before attention, by bringing keys to a standard length.','words.md:73',A+"…modeling_acestep_v15_turbo.py:287-288, 323-341 (`k_norm` RMSNorm).")
c('words','WO5',G,'In ACE\'s training the loss reaches the lyric encoder: loss → generator → keys and content of the seven reading heads → lyric encoder.','words.md:91',
 "modeling_acestep_v15_turbo.py:1701-1776: one MSE flow loss, and the lyric encoder is inside the model. The push goes through ALL cross-attention heads, not only the seven.",
 "loss → generator → keys and content of the cross-attention heads (the seven reading heads among them) → lyric encoder.")
c('words','WO6',G,'Qwen3 was taken ready-made; whether ACE\'s authors trained it further, their report does not say.','words.md:91',
 "The report is silent, but the released code is not: the text encoder is outside the model, its outputs are computed beforehand with no gradient ("+A+"acestep/training/dataset_builder_modules/preprocess_lyrics.py:24; training takes `text_hidden_states`, `lyric_hidden_states` as inputs).",
 "ACE's released code uses it frozen, as Qwen published it. Their report does not say whether the first training did the same.")
c('words','WO7',O,'the embedding table: only the rows of tokens that occur get a gradient. A rare piece like « фл» gets few lessons in a whole training run, « the» gets millions. This may be one reason why ACE sings English more safely than Russian *(inferred)*.','words.md:93; claims.md:47 (russian-rare)',
 "The embedding table is Qwen's, not a trained part of ACE (WO6): nothing shows ACE's training ever changed it. No source gives counts of these tokens in ACE's data. The lessons land in ACE's input matrix and lyric encoder.",
 "ACE's lyric encoder learns what each token sounds like from the songs it saw. A rare Russian piece was probably seen much less often than « the». This may be one reason why ACE sings English more safely *(guess)*.")
c('words','WO8',F,'For Chinese and some other scripts the authors turned half of the lyrics into sound spelling during training, to share lessons between languages. They name Chinese, Japanese and Thai as examples, not Russian *(source)*.','words.md:93-94',
 "2602.00744 2.3: 'For non-Roman scripts (e.g., Chinese, Japanese, Thai) ... converting 50% of lyrics into phonemic representations ... share phonological representations across languages'. Add one sentence: Cyrillic is also a non-Roman script, so Russian may be included; the report does not say.")
c('words','WO9',O,'| Latin spelling for single words | ACE learned sound spelling for other scripts | small | idea, untested |','words.md:101',
 "Not untested: 2026-12-21 stress study (exp_output/ace_stress/report.md, text-to-music, Russian, 15 seeds): Latin with acute helped stress (0.65) but cut recall to 0.40; 'Never feed ACE ... romanised Russian'. Only untested for a single word inside a cover.",
 "| Latin spelling for one word | whole lines in Latin lost many words in text-to-music; one word inside a cover is untested | small | weak idea |")

# judges
c('judges','JU1',M,'from a list of 59 letters and signs, or a **blank**','judges.md:38',
 "The v4_ctc raw head has 61 classes: 60 symbols (space, apostrophe, 26 Latin, 32 Russian) plus the blank (checkpoint ~/.cache/gigaam/v4_ctc.ckpt `cfg.heads.raw.num_classes: 61`; exp_output/number_guide/chiA_s6/judges.json `vocab: 60`). scripts/number_guide/check_path.py:43 subtracts 1 by mistake, so the checker passed it.",
 "from a list of 60 signs (Russian and Latin letters, space, apostrophe), or a blank. Also fix check_path.py.")
c('judges','JU2',F,'GigaAM ... writes one symbol every 40 ms','judges.md:38',"Measured (ctc_hop_s 0.04). Source note: the version used is **GigaAM v4_ctc** (Zapformer, HuBERT-style pretraining, D+'gigaam-v4-readme.txt':54-61). The saved paper arXiv 2506.01192 describes v2 (Conformer). It must not be cited for v4.")
c('judges','JU3',N,'The recogniser waits until it is sure.','judges.md:51','No saved source; CTC models do emit late, but our note does not test why.','The letters come later than the sounds. This is usual for this kind of recogniser *(inferred)*.')
c('judges','JU4',N,'It cannot tell us whether ACE sang «флешки» or «флэшки», because it learned that people *write* флешки.','judges.md:62','Reasonable reading of the loss table; nothing about GigaAM training text is published for this.','It cannot tell us ... probably because it learned that people write флешки *(inferred)*.')
c('judges','JU5',G,'a recogniser has a language model\'s habit inside: it bends unclear sound towards likely words.','judges.md:66',
 "True by design for Whisper (arXiv 2212.04356: 'our decoder is an audio-conditional language model'). For GigaAM CTC the pull is weak: scripts/music_eval/asr.py: 'CTC: acoustic, weak language prior, so it does not invent fluent text'.",
 "Whisper has a language model inside; GigaAM has a much weaker habit of the same kind.")
c('judges','JU6',O,'That is why two recognisers judge every take.','judges.md:66',
 "scripts/music_eval/evaluate.py:35: Russian uses GigaAM and Whisper; English uses Whisper only.",
 "That is why two recognisers judge every Russian take. English takes have only Whisper.")
c('judges','JU7',G,'A small network (CREPE) reads the pitch 100 times a second.','judges.md:70',
 "arXiv 1802.06182; scripts/music_eval/pitch.py uses torchcrepe `model=\"full\"`, the LARGEST variant.", "A network (CREPE) reads the pitch 100 times a second.")
c('judges','JU8',F,'The pitch program adds a little random noise on purpose, up to 0.2 semitones, to hide its coarse steps.','judges.md:84',
 "torchcrepe/convert.py:16-17 and :51-57 ('Trade quantization error for noise', triangular, ±20 cents). It is the torchcrepe program, not the CREPE paper.")
c('judges','JU9',O,'Swing and slides cost points that no listener would take off.','judges.md:86',
 "Not tested. The nearest document gives another cause: 2026-12-21-electro-swing-acceptance.md:40-43: the guide itself reads kappa only 0.52-0.56 on a narrow, repetitive melody.",
 "Our good songs fail it. The cause is not clear: swing, slides or a narrow tune may all cost points *(guess)*.")
c('judges','JU10',F,'It learned from 2,399 songs rated by 16 trained musicians *(source)*.','judges.md:102',
 "arXiv 2505.10793: '2,399 songs ... 16 expert raters with formal musical education'; each song rated by 4 of them; their benchmark trains on 2,199. Gives five marks 1-5 ✓.")
c('judges','JU11',G,'SongEval may be used for non-commercial work only','judges.md:106',
 "The local clone's README says CC BY-NC-SA 4.0 (/home/newub/w/SongEval/README.md:5, 73-74), but its LICENSE file is Apache 2.0. The sources disagree.",
 "SongEval's README says non-commercial use only (its LICENSE file says otherwise), so we treat it as non-commercial.")
c('judges','JU12',O,'When two versions were both fine, the difference was 0.02 to 0.06','judges.md:104',
 "0.02-0.06 holds for the sampler and rounding tests only. docs/research/2026-12-23-chiaki-guide-retest.md:36: Awata 3.72 against CHiAKi 4.11 in Russian jazz (Kirill liked takes of both), English 4.00 against 4.16.",
 "Between two settings of one guide the difference was 0.02 to 0.06; between two guide singers it was up to 0.39.")
c('judges','JU13',G,'in one test the picked take of 8 had recall 0.92, the average take 0.84.','judges.md:110 (also learning.md, Best of N)',
 "docs/research/2026-12-20-ace-lyric-coverage.md:19-20: plain text-to-music (not covers), pick made by ACE's own lyric score, recall by Whisper. It is the first of four songs (also 0.75/0.62, 0.77/0.49, 0.90/0.75). The judges chapter does not say who picked.",
 "In one test on songs made from text alone, ACE's own word score picked 1 of 8: Whisper found 92 % of the words, against 84 % for the average take.")

# learning
c('learning','LE1',M,'| Guide singer: length, pitch, tension | do what the recorded singer did | difference, squared or similar *(source)* |','learning.md:41','Same as SG6.',
 "| lengths | ... | difference *(source)* |  and  | pitch, tension | walk from noise to the recorded curve | flow loss *(source)* |")
c('learning','LE2',G,'acoustic network: flow loss + 0.2 · error of the rough picture *(source)*','learning.md:42','Same as SG8: DiffSinger default.', "Add '(DiffSinger default)'.")
c('learning','LE3',M,'fool a judge + 2 · judge\'s features + 45 · mel difference *(source: HiFi-GAN; CHiAKi\'s own settings are not published)*','learning.md:43',
 "FALSE: CHiAKi's vocoder publishes its recipe: github.com/chiakich/chiaki-vocoder NOTES.md and finetune/training_config.yaml (saved: D+'chiaki-vocoder-notes.txt', D+'chiaki-vocoder-training-config.txt'). Mel weight 45 (`lab_aux_melloss: 45`), plus STFT loss, extra judges (multi-resolution, CQT), hand-made harmonic/breath losses, and a last stage that learns from its own previous version. The modified code for some losses is not published. The voicebank ships 2026.12.1; the saved config is 12.2's last stage.",
 "fool several judges + mel difference (weight 45) + extra sound losses *(source: the CHiAKi vocoder's own notes)*. The 2 · judge's features is HiFi-GAN's weight.")
c('learning','LE4',F,'The HiFi-GAN form: judge gives 0.3, loss (0.3 − 1)² ... recordings (1) from copies (0)','learning.md (A judge as a teacher)','arXiv 2010.05646, eq. 1-2 (least-squares GAN).')
c('learning','LE5',G,'| Encoder and decoder | give the sound back | spectrum + fool a judge + thin cloud *(source)* |','learning.md:44','Same as LA5: spectrum loss is Stable Audio Open\'s; ACE removes the cloud loss at the end.', "... *(source: Stable Audio Open; ACE's report for the judge and the cloud)*")
c('learning','LE6',F,'| Generator | walk from noise to the song | flow loss, then distillation *(source)* |','learning.md:46','2602.00744 section 4; modeling code training_losses. Reward learning exists for other ACE variants, not ours.')
c('learning','LE7',F,'| Recogniser | write the right letters | CTC *(source)* |, sound and text without saying when each letter comes','learning.md:47, 66',
 "D+'gigaam-v4-readme.txt':54 (fine-tuned with CTC); Graves et al. 2006 (D+'ctc-graves-2006-pdf.txt'). The by-hand sum 0.80 is correct. Before CTC, v4 was pretrained without text (HuBERT-style).")
c('learning','LE8',G,'| Taste model | give the marks people gave | difference to the marks *(source)* |','learning.md:48',
 "2505.10793 says the predictors 'regress aesthetic ratings'; it does not publish the loss of the released model.", "| ... | predict the marks *(source)*; the exact loss is not given |")
c('learning','LE9',F,'The straight-through estimator says: round on the way forward, and on the way back act as if you had not.','learning.md:78','arXiv 1308.3432; 2309.15505.')
c('learning','LE10',N,'The risk is known from images: the push finds changes that please the judge and not the ear.','learning.md:119; claims.md:53 (fool-judge)',
 "The chapter has no source. Found and saved a better one, about speech itself: Carlini & Wagner, arXiv 1801.01944 (D+'audio-adversarial-asr-abs.txt'): for a recogniser (DeepSpeech) they make audio over 99.9 % similar that is transcribed as any chosen phrase. With it the sentence is FAITHFUL.",
 "The risk is known: a push can make a speech recogniser read any words from sound that hardly changed *(source)*.")
c('learning','LE11',F,'Reward for word attention, as ACE\'s authors describe | our model did not get that lesson | their scoring code is public','learning.md:153',
 "2602.00744 4.2 (AAS reward); D+'hf-ace-step-15-card.txt' table: acestep-v15-turbo RL ❌; "+A+"acestep/core/scoring/dit_score.py.")

# README
c('README','RE1',O,'**Most of the song is settled at the first of five steps.** What the guide says there decides nearly everything.','README.md:37',
 "docs/number-guide/findings.md 'Most of the song is decided at the first step': the first guess is 0.935 like its own end but only 0.63-0.64 like other seeds, 'so this is about the take, not only about the shared guide'. Measured on four seeds of one song.",
 "Most of a take is settled at the first of five steps, by the guide and the seed together. So the best place to improve a song is before and at that step.")
c('README','RE2',F,'The authors\' per-step correction (DCW) | they switch it on for our model, ComfyUI lacks it','README.md:50',
 A+"…modeling_acestep_v15_turbo.py:1887 (`dcw_enabled: bool = True`), inference.py:159-166; no `dcw` code in ComfyUI/comfy.")
c('README','RE3',F,'No part was trained for our goal. Each network had its own school.','README.md:38','See the training sources in singer, latent, learning.')

order=['score','singer','latent','codes','words','judges','learning','README']
cnt=collections.Counter(r[2] for r in R)
out=['# Citation check: number guide chapters (not the generator chapter), 2026-12-24','',
'Checked against saved papers, authors\' code and our own documents. `D/` = `'+D+'`. Line numbers are in `docs/number-guide/`.','',
'## Counts','','| Rating | Count |','|---|---|']+[f'| {k} | {cnt[k]} |' for k in (F,G,M,O,N)]+[f'| total | {len(R)} |','',
'## Fix first','']
for i in ['SG1','LE3','SG6','SG2','SC1','WO7','LA1','CO1','JU1','JU12']:
    r=[x for x in R if x[1]==i][0]; out.append(f'- **{i}** ({r[2]}, {r[4]}): {(r[6] or "")}')
for ch in order:
    out+=['',f'## {ch}','']
    for r in [x for x in R if x[0]==ch]:
        _,i,rt,q,w,e,fx=r
        out+=[f'### {i}: {rt}','',f'> {q}','',f'Where: `{w}`','',f'Passage and comparison: {e.replace("D+",chr(68)+"/")}']
        if fx: out+=['',('Corrected: ' if rt!=F else 'Note: ')+fx]
        out+=['']
out+=['## mix and claims','',
'The mix chapter has no *(source)* statement and no claim about how a network was trained. Its document numbers were checked: cymbal drums 16.4 dB, 9 % and 82 % words, the five-row guide table (9/1.45, 64/1.26, 65/1.15, 71/1.36, 82/1.08; K = 3, 8 seeds, old jazz) and 8 of 8 against 0 of 8 dropouts all match `2026-12-22-ace-cover-input-math.md:198-230` and `2026-12-23-long-vowels-and-barks.md:74-80`.','',
'One data point to look at (not rated as a citation): `mix.md:105` and claim `cymbal` say the covers keep no more of the steady tones than control frequencies. In `exp_output/number_guide/mix/cymbal.json` this holds at 3150, 5370, 6829 and 8121 Hz, but at 4409 Hz the covers stand 4-7 dB above their surroundings against about -3 to +1 dB at the control (jazz 6.8 / -0.7, English 6.1 / -1.7; guide 11.8). Safer wording: "The three highest tones do not survive."','',
'"Claims of the other chapters" table: change rows `long-vowels` (SC1), `singer-copied` (SG1, SG2: Awata, two changes at once), `russian-rare` (WO7), `cymbal` (above), `swing-guide` (SC2), `fool-judge` (LE10: the source is about speech, not images). The other rows state condition and status correctly; `bass-swing` could add that the same doc says the probe "may be reading ACE\'s own bass".','',
'## Not rated','',
'General background with no saved source and not about how one of our networks was trained: LLM tokenizers are lossless and LLMs are bad at counting letters; a chatbot learns first to predict and then from rewards; a spectrum loss alone sounds dull (mentioned in LA5). Keep as background or mark *(inferred)*.','',
'## Fetch notes','',
'Saved today into `docs/research/sources/2026-12-24-number-guide/`: chiaki-vocoder-training-config, chiaki-vocoder-notes, bert-pdf, audio-adversarial-asr-abs, gigaam-v4-readme, qwen3-embedding-06b-card, ctc-graves-2006-pdf, bigvgan-2206-04658-abs. All HTTP 200. **Wrong fetch:** slug `bigvgan-abs` (arXiv 2206.04825) is an unrelated algebraic-geometry paper (my wrong number); do not cite it, delete it if unwanted.']
open('report.md','w').write('\n'.join(out))
print(cnt,len(R))
