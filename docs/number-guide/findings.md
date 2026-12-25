# Findings: things we can use, found while writing the number guide

Kirill, 2026-12-24: "We are doing this hunting for possible improvements so if we see something we can use let's write this down", and
"Stuff like head 4 peculiarities is exactly why we are doing this. Let's make sure to document this". This file is mutable: add as we go, mark what
was tried. **Measured** = we have the number. **Inferred** = follows from code or numbers, not tested. **Guess** = an idea.

Unless a line says otherwise, a measurement is from one take of one song. *(source)* = a paper or the authors say so. Scripts in `scripts/number_guide/`.

## The same seed did not always give the same take (fixed)

- **Measured.** ComfyUI's audio encoder adds a small noise ("jitter") to the guide's latent (0.0003 against a signal of 1.02) and never seeds it. (ACE's own code also samples
  this noise; it is normal for this kind of encoder.) The noise continues from whatever the
  server ran before. So the same take, asked for after a different job, came out different; asked for after the same job, it came out identical (tested on a live server with restarts).
- **How much.** Eight seeds of the Russian jazz, with three versions of the jitter: the finished latents are 0.98-0.995 alike (cosine) and the sound correlates 0.93-0.97. Two different take
  seeds are only about 0.62 alike.
- **What it does to our scores** (harness; same seed with other jitter, against another seed; median difference, largest in brackets):
  word recall 0.007 (0.03) against 0.030 (0.10); melody kappa 0.015 (0.06) against 0.053 (0.19); SongEval 0.02 (0.09) against 0.14 (0.46). So jitter is about a quarter of the seed noise or
  less. Median recall is 0.94 with jitter off and 0.93 with it on: no difference we can see on eight seeds. **Rule:** on one take, a recall difference below about 0.03 can be jitter alone.
- **Our old comparisons.** I first wrote that they were "never fully matched". That was too strong: inside one batch, seeds run in the same order, so two arms mostly got the same jitter.
  The first seed of a batch, and any single take made again later, did not.
- **Fixed 2026-12-24.** New node `AceStepEncodeGuide` (in `ace_cover_control`) with `jitter` = off or seeded, and `run_cover.py --jitter off | <number> | stock`, off by default and saved
  with every take. Off and seeded both gave bit-identical audio after restarts and after different jobs. Takes made before this date used `stock`; to repeat one as closely as possible
  use `--jitter stock`, but an exact copy is not guaranteed. Exact repeats also need the same computer and library versions.

## Seven heads read the lyrics

- **Measured** (`attention_heads.py`; Russian jazz, blues, English jazz; jazz at the first step we run, the other two at the third). Of 384 cross-attention heads, seven follow the sung words: layer 2 head 6;
  layer 3 heads 10 and 11; layer 4 head 3; layer 5 heads 8 and 9; layer 6 head 8. In the jazz each picks the right word for 86-100 % of the 64 words; the best holds 76 % of its attention on the word being sung.
  They are the heads ACE's own lyric score reads; our script found them without that list. In English they are less clear: layer 4 head 3 is right for 42 %.
- **Measured: the song needs them, on three songs** (8 seeds each, `cover_lab.py`; tables in `exp_output/number_guide/heads_off*/results/`). The seven off: word recall 0.94 → 0.00 (Russian jazz), 0.89 → 0.03 (blues),
  0.91 → 0.14 (English); every line lost. The tune stays: notes right 87 / 84 / 88 % against 88 / 87 / 88 % normally, 89 / 87 / 87 % with seven strong others off, and 16-21 % for a shuffled tune (`tune_check.py`, repeated 2026-12-25 with the repeatable pitch reader).
  Clicks rise (1 → 6.5, 6 → 12, 2 → 8).
- **The control had to be made fairer.** My first control, seven random heads, happened to pick weak ones (the reviewer measured 3-6 times less output than the seven). The seven strongest other heads of layers 2 to 6 (5.1, 5.4,
  3.13, 6.0, 6.12, 6.1, 5.5) add at least as much, and without them recall is 0.90 / 0.89 / 0.89 (p .12, 1.0, .16). **Rule:** a control must be as big as the thing it controls.
- **Without the words the model invents its own.** English takes came out with fluent made-up lyrics ("did i get so lost in your dream"), Russian ones with syllables. Whisper wrote nothing for the Russian jazz only because its filter
  threw the clips away, so that zero is not a second witness.
- **By-product: a scat singer.** Usable for a wordless chorus or an intro (**guess**; needs an ear, more clicks).
- **The list fits Russian better.** In English layer 1 head 9 (.57), layer 4 head 5 (.52), layer 6 head 5 (.52) and layer 2 head 7 (.50) find the right word more often than layer 4 head 3 (.42).
- **Measured: they find their place from the guide in the start.** Share on the sung word (layer 3 head 10): 76 % with guide and hints, 35 % with silent hints, 3 % with silence in the start and hints kept.
- **Heads come in pairs that share keys and content** (3.10 with 3.11, 5.8 with 5.9). A change to a key touches both; to change one head, act on its query or score.
- **Ideas.**
  - **Lost-word alarm (inferred; similar alarms work in speech synthesis, not tested for singing).** Watch the seven heads word by word. It would work for names like «Умка», which recognisers mishear.
    Test: does low attention on a word predict the misses we have already heard? **Trap:** short words («не», «зал», «сам») get the least attention even in a good take, and «Умка» gets plenty (0.61, 49th of 64) while the
    recogniser hears it in only 3 of 8 takes. So compare a word with itself across takes, never with other words. A single number for the whole song, like ACE's own score, would hide one lost word.
  - **Word push (guess; done in image models).** Raise the score of chosen word tokens in these seven heads only.
  - **Small LoRA (inferred).** Cross-attention in layers 2-6 only: 10 % of the usual size.
  - **Which head choice is best?** For speech recognisers, a better choice of heads made word timing much better than the built-in one *(source)*. Ours may improve too.

## Many other heads lean on one empty token

- **Measured: layer 2 head 4.** On average 46 % of its attention (7-78 %) sits on one token, the stress mark in the first «флэ́шки», whatever is sung. Averaged over the song, 289 of the 384 heads have that token as their favourite (six of the seven reading heads too; only 80 heads during every word), though most
  give it only 10-25 %. In the blues 300 heads favour a full stop; in English 273 favour a comma.
- **Known elsewhere** as an attention sink: language models do this with first tokens, full stops and commas *(source)*.
- **Tested: is the small content the cause? Only partly.** What this head could copy from the token is 0.60 long (typical 10.04; over all heads about a quarter of the typical length). When we made the token's vector normal, 264 heads
  (third step, 285 before) still favoured it and head 4 fell from 44 % to 23 %. When we shortened other tokens, no head moved to them. A token set to exactly zero drew 44 heads. So the key attracts; the small content makes it harmless.
- **Tested: does the song need that token's content?** No, not in this song. With its content set to zero in all layers: recall 0.92 against 0.94 (p .44), melody the same, latents 0.98-0.995 alike, which is as small as the encoder's jitter.
- **What it means for us.** Nothing to repair. In some image models such tokens do carry meaning *(source)*, so test before removing any.
- **How we nearly got it wrong.** I first reported head 4 as following the word: it did look at the word while it was sung. It also looked there the rest of the time. Always compare with the attention at other times.
  The second error: the score's clock starts 1.82 s before the cover's, so all heads looked broken until the times were shifted.

## Most of the song is decided at the first step

- **Measured.** After the first of our five steps the generator's guess has cosine 0.935 with the finished latent (0.93-0.94 for four seeds). The same guess has only 0.63-0.64 with the finished takes of other seeds, so
  this is about the take, not only about the shared guide.
- **Use it (inferred; works in image models).** Judge a take after one step and spend the time on more seeds. Around single words the first guess is 0.88-0.98 like the end (lowest: «весь»), so words are mostly fixed too. Still open: does a lost word already show? Covers take about a second each now, and scoring takes longer than
  making them, so the gain is in cheaper scoring, not in faster generation.

## The caption hardly competes with the lyrics for attention

- **Measured.** Caption tokens get 1-2 % of cross-attention in the layers that read the words and 8 % in the last. `2026-12-22-ace-cover-input-math.md` said the caption takes attention from the lyrics through the shared
  softmax. That explanation of the neutral-caption gain is weak. The gain itself stands; its cause is open.

- **Corrected by the review.** Only the keys are brought to one length, not the contents. Caption contents are about 30 times longer, so the small share still brings an answer 0.6 to 1.2 times as large as the words' (layers 2-6). 58-95 % of it is the same at every moment, and it points against the words' answer, so much of it cancels. In the seven
  reading heads it is really small (0-0.23 times). So the caption may well disturb the *other* heads: a possible reason for the neutral-caption gain, not tested. `reviews/path/maths-b/probe_caption.py`.

## A word two places away can change a stress mark completely

- **Measured** (lyric encoder only). «пу́льты» → «но́ты» makes the row of the stress mark in «флэ́шки» unrelated to what it was (cosine −0.18), while its letters stay at 0.998. «пу́льты» → «ка́рты» does nothing. All changes that move it give −0.12 to −0.18, as if the mark had two states. Most heads of the generator stare at a stress mark or a sign.
- **Use it (guess).** It may be one reason why a small change of text gives a different take. Test: the two texts, same seeds, compare whole takes. `reviews/path/maths-b/probe_lyrics.py`, `probe_more.py`.

## The same words are lost in every take

- **Measured** (3 songs, 8 seeds, main recogniser). 61-78 % of all losses are words that are lost in at least 4 of 8 takes: «будит», «экраны», «Умка», «гостю»; «музее», «киоск», «и»; "Umka's", "'em". Some are only spelling («будит» written «будет»).
- **Use it.** More seeds do not save such words; another line may. List them after every batch, check them once by ear, take the spelling cases out of the score. Recall 0.94 is near the top of this ruler, so "no difference in words" at that level says little. `reviews/path/adversarial/probe_lost_words.py`.

## Facts we had and did not use

Found by the hostile review of this guide in our own documents.

- **The guide's clarity does not predict the cover's** (CHiAKi: 0.67 in the guide, 0.93 in the covers). So do not choose guide renders by the recogniser.
- **Short lines save words:** same blues, same 60 bpm, lines of about 9 s instead of 16 s: 0.51 → 0.81. Rule: at most 11 s per line, at least 1 note per second. Since 2026-12-24 the build warns about it.
- **CHiAKi is weak in the blues:** only 79-86 % of the notes in the covers have a readable pitch, against 94-97 % with Awata.
- **The buzz number has no clean direction** (`exp_output/music_eval/report.md`). Do not decide with it alone.

## The melody score punishes consonants

- **Measured with made-up voices.** Kappa counts every frame of a note, also where the voice has no pitch. Perfect pitch but 18 % silence in each note gives 0.72, 25 % gives 0.59. Our jazz take has 18 % such frames. Being 80 ms late costs nothing; a 0.1 s slide into each note gives 0.73.
- **But it does not show that the gate is wrong:** 0.72 passes the limit of 0.50. Only with a slide of 1.5 semitones into every note does a right tune fall to 0.46. Older covers of ours reach 0.69-0.80, and the blues fell from 0.48 to 0.30 with the change to CHiAKi, so the gate may hear a real weakness.
- **Done.** The gate now asks for 75 % of the notes right. It was checked on good and bad takes with a rule written before (`docs/research/2026-12-24-measure-repair.md`). Kappa is still reported. `reviews/path/maths-b/probe_kappa.py`.

## Training

- **Measured on one example.** The gradient of the word-query matrix in layer 3 is concentrated: one direction holds 64 % of it, 8 hold 83 %, 64 hold 97 %. About half of that is a part all sound tokens share. It fits the idea of LoRA and does not
  prove it: full training on code and maths needed far more directions *(source)*. LoRA's authors name a new language as a case where a small rank may fail, which matters for Russian.
- **Read from code: the half-strength trap.** ComfyUI does not read the trainer's α, so a LoRA made with the usual α/r = 2 loads at half strength. Set strength 2.
- **Measured.** One song, all 24 layers, forward and backward, LoRA on one matrix: 9.8 GB (16-bit), 11 GB (32-bit). A LoRA on all layers needs somewhat more; it should fit on our card.
- **Measured.** In 16-bit arithmetic a small training step can look good or bad by rounding alone: loss changes below about 0.0001 are noise. Compare losses in 32-bit.
- **Idea (source: image models).** Train the LoRA on ACE's slow model and load it into the fast one, so the fast model keeps its sharpness.
- **From the report.** ACE's authors rewarded word attention that covers all words, moves forward and is strong. Our model did not get this training. They also suggest such scores for ranking takes, and their scoring code is
  public: `acestep/core/scoring/dit_score.py`.

## Five steps are enough

- **Measured** (Russian jazz, 8 seeds). The Heun sampler (9 network runs) and 16 steps from the same start (10 runs) give the same song as our 5 runs: latents 0.99 alike, words and notes the same, SongEval 0.02-0.03 lower. So sound problems
  do not come from too few steps.
- **Measured.** Chunk mask 2 destroys the song. The authors' code means to send it but really sends 1, as ComfyUI does. Details: `docs/research/2026-12-24-ace-sampler-experiments.md`.

## ComfyUI turns our guide into other codes than ACE's authors would

- **Read from code and confirmed by two tests.** When the guide is rounded into codes, ComfyUI squashes the numbers twice; the authors squash once and then clip. So two of the eight values in a slot can never appear in our covers. Only 0.6 % of
  our codes are the ones the authors' code gives. Silence and ACE's own planner both show that the authors' way is the trained one.
- **Measured** (three songs, 8 seeds). Correct codes lower the ringing in both jazz songs (6.7 → 5.7 and 7.2 → 6.6 dB) and raise the metallic buzz in all three songs, over our provisional limit. The blues loses tune, and words for one recogniser (0.89 → 0.85; the other says 0.89 → 0.88, p .44) (notes right 87 → 80 %). By the rule written before, **we keep what we have**
  and Kirill compares by ear: `listen_2026-12-24_rounding/`. Why the blues suffers is not known.
- **Use it:** choose the rounding per song, like a seed, once it is a switch in our node. Details: `docs/research/2026-12-24-comfyui-code-rounding.md`.

## The covers sing on time; the reading head is the one that is late

- **Measured** (Russian jazz, 8 seeds, about 290 letters each). The recogniser hears each letter in the cover 0.03 s *before* the same letter in the guide's voice (median). Its grid is 0.04 s, and 0.018 s of it is ComfyUI's cut (above), so this is "on time". Late reading heads (0.05-0.2 s after the score) are therefore not caused by late singing.
- The spread is small too: eight of ten letters lie between 0.08-0.12 s early and 0.01-0.04 s late.

## ComfyUI cuts 18 ms off the start of our jazz guides

- **Measured and read from code.** A latent frame is 1920 samples. Our jazz guide has 3,150,545, so 1745 are left over. ComfyUI (`comfy/sd.py`, `vae_encode_crop_pixels`) cuts such a rest from *both* ends: 872 samples, 18.2 ms, are gone from the start. Encoding the guide from sample 872 gives exactly the latent of the real run (cosine 1.0000);
  from sample 0 only 0.77.
- **Effect.** The whole cover runs 18 ms ahead of the guide and the score: all jazz guides since 2026-12-23. The blues guides lose 5 or 10 ms. This eats most of the 20 ms by which we place the singer behind the beat, but the band moves with the voice, so inside the song nothing shifts. It matters when a cover is
  laid over our own stems, and it explains part of the "0.03 s early" below.
- **Fixed for new guides:** `scripts/music_symbolic/guide.py` makes every guide a multiple of 10 frames long (0.4 s). Old guides stay as they are, because with a new length the same seed gives another take.

## Our melody score trembles

- **Measured.** The same file scored five times gives kappa 0.33-0.38 (Russian jazz), 0.28-0.31 (blues), 0.44 every time (English). Cause, read from code: the pitch tracker (torchcrepe) adds random noise of up to 20 cents to every value. With a fixed seed all five runs agree. **Fixed:** test bench 1.5 switches the noise off.
- **What it means.** Differences of about 0.04 in kappa between two single takes are chance. Medians of 8 seeds are steadier, and "notes right" and pitch accuracy hardly move (0.004). Words, clicks, ringing and taste are not touched. The kappa drop of the blues in the rounding test (0.31 → 0.25) is larger than this and stands
  next to "notes right" falling 87 → 80 %.
- **Fix (not done yet):** a fixed seed, or no noise, inside `scripts/music_eval/pitch.py`, and a new version number of the test bench. Script: `scripts/number_guide/pitch_dither.py`.

## ACE does not copy our tinny cymbal

- **Measured.** The guide's ride cymbal is five steady tones (3150, 4410, 5370, 6830, 8120 Hz). The one at 8120 Hz lies just above the band we carve, so it reaches ACE untouched. In the guide the three highest stand 25-35 dB above their surroundings. In the covers 0-3 dB
  is left (three songs, 8 seeds), no more than at control frequencies. ACE puts its own cymbals there, so this is not where ringing comes from. No fix needed.

## One letter or one stress mark changes how a word is cut

- **Measured with ACE's tokenizer**, after another word: «флэ́шки» → « фл», «э», stress, «шки». «фле́шки» → « ф», «ле», stress, «шки». «флешки» without stress → « фл», «еш», «ки». At the start of a line «флэ́шки» → «ф», «л», «э», stress, «шки».
  So a stress mark or a respelling gives the model different pieces, not just a hint about sound. A word that keeps failing can be moved from the start of a line to its middle, or respelled *(idea, not tested)*.
- **Measured.** The first and the last «флэ́шки» of the song enter the lyric encoder as the same numbers and leave its last layer 0.93 alike (0.72 after the final normalisation, which the generator reads). So the rest of the song does change the word.

## Settings nobody has turned

The parameter inventory found 43 settings with no trace of a test (three of them tested since): ACE's own per-step correction (DCW), repainting one line, the larger model, and more. They stand on
the first page of `parameters.md`; the ranked list of all ideas is in `README.md`.

## Open questions

- The reading head moves to a syllable 0.05-0.2 s after the score says it starts, and catches up over the steps. The singing is on time (above), so why is the head late?
- Why that stress mark, out of many? Three other tokens have even shorter vectors and are nobody's favourite.
