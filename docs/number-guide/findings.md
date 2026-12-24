# Findings: things we can use, found while writing the number guide

Kirill, 2026-12-24: "We are doing this hunting for possible improvements so if we see something we can use let's write this down", and
"Stuff like head 4 peculiarities is exactly why we are doing this. Let's make sure to document this". This file is mutable: add as we go, mark what
was tried. **Measured** = we have the number. **Inferred** = follows from code or numbers, not tested. **Guess** = an idea.

All measurements: one take per song, one step of the generator, unless a line says otherwise. Scripts in `scripts/number_guide/`.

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

## Seven heads read the lyrics, the rest mostly park

- **Measured** (`attention_heads.py`; Russian jazz, blues, English jazz). The generator has 384 cross-attention heads. Seven do nearly all the reading:
  layer 2 head 6; layer 3 heads 10 and 11; layer 4 head 3; layer 5 heads 8 and 9; layer 6 head 8. The best puts 81 % of its attention on the word being
  sung (76 % blues, 60 % English) and picks the right word for all 64 words of the jazz. They are the heads ACE's own lyric score reads.
- **Measured: layer 2 head 4.** It puts 44 % of its attention on one token, the stress mark in the first «флэ́шки», through the whole song, whatever is being sung.
  285 of the 384 heads have that same token as their favourite. In the blues 300 heads favour a full stop; in English 273 favour a comma.
- **Why.** Softmax must hand out 100 % even when a head has nothing to say. The favourite token always has one of the shortest encoder vectors in the song
  (0.97 against a median of 6.87), and the vector a head would add from it is about a fifth of the usual length. So parking there adds almost nothing. This is
  known in language models as an attention sink; that the short vector is the cause is **inferred**.
- **How we nearly got it wrong.** I first reported head 4 as following the word: it did look at the word while it was sung. It also looked there the rest of the time. Always
  compare with the attention at other times. The second error: the score's clock starts 1.82 s before the cover's, so all heads looked broken until the times were shifted.
- **Ideas.**
  - **Lost-word alarm (inferred).** Attention of the seven heads on each word, while it should be sung, may tell us a word is being lost without any speech recogniser. It would work for names
    like «Умка», which recognisers mishear. Test: does low attention on a word predict the misses we have already heard?
  - **Word emphasis (guess).** Raise the score of chosen lyric tokens in these seven heads only, to push a weak word through.
  - **Small LoRA (inferred).** If the aim is words, train cross-attention in layers 2-6 only: 10 % of the usual LoRA size, and less room to spoil the sound.
  - **Do our stress marks cost anything? (guess)** The parking token was a stress mark in the jazz. In the other two songs it was punctuation, so marks are not needed for parking.

## The song is almost decided at the first step

- **Measured.** We run five steps. After the first, the generator's guess of the finished latent already has cosine 0.935 with the final one; after the second 0.969.
- **Use it (inferred).** A bad take could be thrown away after one step and the time spent on more seeds. Needs a cheap check at that point: the lost-word alarm above.

## The caption hardly competes with the lyrics for attention

- **Measured.** Caption tokens get 1 % of cross-attention in the first layers and 8 % in the last. `2026-12-22-ace-cover-input-math.md` said the caption takes attention from the lyrics
  through the shared softmax. In the layers that read the words the caption's share is only 1-2 %, so that explanation of the neutral-caption gain is weak. The gain itself was measured
  and stands; its cause is open.

## Training signal

- **Measured on one example.** The gradient of the lyric-query matrix in layer 3 is mostly low rank: one direction holds 66 % of its energy, 8 hold 84 %, 64 hold 97 %. That is the reason a small
  LoRA can work here. With more varied examples it will be less concentrated.
- **Measured.** One song, all 24 layers, forward and backward, fits in 9.8 GB when activations are recomputed. A LoRA is practical on our GPU.
- **From the paper.** ACE's authors used clean lyric attention as a reward in reinforcement learning. The same reward could rank our takes, or train a LoRA (**guess**).

## Settings nobody has turned

The parameter inventory found 43 settings with no trace of a test: the sampler, the step list, the chunk mask, ACE's own per-step correction (DCW), repainting one line, and more. The ranked
list is on the front page of `parameters.md`.

## Open questions

- In the traced word the reading head moves to a syllable 0.05-0.2 s after the score says it starts. Is that how the head works, or is the cover singing late? CHiAKi covers have looser note
  starts than Awata's, so compare the two.
