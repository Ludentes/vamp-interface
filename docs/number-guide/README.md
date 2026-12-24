# The number guide: one sung word through every network

A long walk with one word. «флешки» starts as two notes on paper and ends as sound in a finished song. On the way it is numbers: a few for the notes, then a picture of sound, then eight short codes, then about 2,000 latent numbers, then sound again. We follow them through every step, with the real values, and then backward, the way networks learn.

**For whom:** someone at home with vectors, matrices and derivatives. Machine-learning words and musical words are explained in each chapter. Notes marked *In an LLM* compare with language models.

**The example:** our Russian jazz, take `chiA_s6`. The word is sung at 4.11 s, on G4 and F#4. The judges chapter uses a twin of this take, `base_s6`: same guide, same seed, made after we switched off a small random disturbance. Its sound is close but not the same.

**Four spellings, one word.** People write «флешки». ACE gets «флэ́шки», because э asks for a hard l and the mark shows the stress. The singer gets sounds: f l e sh kj E. The recogniser writes «флешки» again.

## The map

```mermaid
flowchart LR
  S["Score<br/>122 notes"] --> G["Guide singer<br/>128 M numbers"] --> M["Mix<br/>no network"] --> E["Sound to latent<br/>84 M"] --> C["Codes<br/>210 M"] --> D["Generator<br/>1.6 billion"] --> A["Latent to sound<br/>84 M"] --> J["Judges"]
  E --> D
  W["Words and caption<br/>Qwen3 + 405 M"] --> D
```

| Chapter | What happens to the word | It becomes |
|---|---|---|
| [Score](score.md) | swing, key, seconds | start 4.111 s, 392.0 Hz; then 4.833 s, 370.0 Hz |
| [Guide singer](singer.md) | six speech sounds, a pitch line, a voice | 113 frames × 128 bands, then 57,856 samples |
| [Mix](mix.md) | the band makes room | 1.3 s of stereo sound |
| [Latent](latent.md) | 60 times smaller | about 33 frames × 64 |
| [Codes](codes.md) | only the gist | 8 codes of 16 bits, the first and last only partly |
| [Words](words.md) | text into vectors | 4 tokens × 2048 |
| [Generator](generator.md) | noise becomes music in 5 steps | about 33 frames × 64, new |
| [Latent, back](latent.md) | numbers become sound | 1.3 s of stereo sound |
| [Judges](judges.md) | heard, measured, kept or dropped | ф л е ш к и; 95.5 % of all words found |
| [Learning](learning.md) | the way back | one push for every number |

**Short on time?** Read the generator chapter. In every other chapter read *You are here* and the table *In and out*.

## One word, six clocks

"Frame" means something different in almost every network. This is our word, from about 3.98 s to 5.30 s, in each of them:

| Unit | Length | Our word |
|---|---|---|
| frame of the singer (mel) | 11.6 ms | 113 frames |
| frame of the latent | 40 ms | frames 99 to 132 |
| sound token of the generator (2 latent frames) | 80 ms | tokens 49 to 66 |
| code (5 latent frames) | 200 ms | codes 19 to 26 |
| step of the recogniser | 40 ms | letters at 4.35 to 4.79 s |
| frame of the pitch reader | 10 ms | 131 frames |

*By hand:* latent frame 108 starts at 108 · 0.040 = 4.32 s. It lies in sound token 108 / 2 = 54 and in code 108 / 5 = 21 (rounded down). The chapters follow this frame and this code.

Tables of numbers are written time first: 1640 × 64 is 1640 moments with 64 numbers each.

## Three things to take away

1. **Words and tune travel on different roads.** The words enter through seven attention heads of 384. Switch them off, and the voice sings our tune without our words.
2. **Most of a take is settled at the first of five steps**, by the guide and the seed together. The guide brings the tune and the place of the words; the seed brings much of the rest. So two things matter most: what we give the generator, and which seeds we keep.
3. **No part was trained for our goal.** Each network had its own school. We join them, test the whole, and keep the best takes.

## Ideas, ranked

What we found on the way and could use. Effort is ours, not computer time.

| Rank | Idea | Why it looks good | Effort | Chapter |
|---|---|---|---|---|
| 1 | Push a chosen word harder in the seven reading heads | without these heads there are no words (measured); that a harder push helps is a guess | small | [generator](generator.md) |
| 2 | Set the melody gate (the pass mark for the tune) from songs Kirill likes | good songs fail it today | small | [judges](judges.md) |
| 3 | Several guide renders, keep the clearest | two renders with the same settings differ as much as the largest change we tested | small | [singer](singer.md) |
| 4 | Rounding of the codes as a switch per song | buzz rose in all three songs, but the tune got worse only in the blues | small, after Kirill's ear | [codes](codes.md) |
| 5 | The authors' per-step correction (DCW) | they switch it on for our model, ComfyUI lacks it | medium | [parameters](parameters.md) |
| 6 | Lost-word alarm from the heads | tells *where*, without a recogniser | medium | [generator](generator.md) |
| 7 | Sing one line again (repaint) | saves a good take with one bad line | medium | [parameters](parameters.md) |
| 8 | Small LoRA on liked takes | the only idea that changes the model itself | large | [learning](learning.md) |

**Tried and closed:** a second look in each step (Heun), twice as many steps, and telling ACE to repaint everything (chunk mask 2). All measured, no gain.

## Symbols

| Sign | Meaning |
|---|---|
| x | the state: the song while it is being made, 1640 × 64 |
| t | how noisy the state is: 1 noise, 0 music |
| v | velocity: which way to move the state |
| K | how many of the 8 steps we skip at the start (3) |
| q, k, c | query, key, content of an attention head |
| w | a share of attention, 0 to 1 |
| W | a matrix of learned numbers |
| L | loss |
| A, B, r, α | the two small matrices of LoRA, their rank and volume. In the score chapter r is the swing ratio; in the latent chapter α belongs to the bend "snake" |
| p, f | pitch as MIDI number, as vibrations per second |

## Words used everywhere

| Word | Meaning | Explained in |
|---|---|---|
| ACE | the music generator we steer (ACE-Step 1.5) | [generator](generator.md) |
| ComfyUI | the program that runs ACE on our computer | [codes](codes.md) |
| Guide | our rough recording that ACE follows | [singer](singer.md) |
| Cover, take | the finished song; one take per seed | [generator](generator.md) |
| Seed | the number that picks the noise | [generator](generator.md) |
| Layer | one round of processing in a network | [generator](generator.md) |
| Bias | a fixed learned number added at the end of a weighted sum | [latent](latent.md) |
| Cosine | likeness of two lists of numbers: 1 same direction, 0 unrelated, −1 opposite | [generator](generator.md) |
| Latent | compressed sound, 64 × 25 per second | [latent](latent.md) |
| Code, hint | the guide in 16 bits per 200 ms; the same turned back to 64 channels | [codes](codes.md) |
| Token | one item of a list a network reads | [words](words.md) |
| Head | one small search engine inside attention | [generator](generator.md) |
| Mel | picture of sound, 128 bands | [singer](singer.md) |
| dB | loudness as a ratio | [mix](mix.md) |
| Recall | share of our words that were heard | [judges](judges.md) |
| Notes right | share of notes sung within half a semitone | [judges](judges.md) |
| Loss | one number that says how bad a result is; training makes it smaller | [learning](learning.md) |
| Discriminator | a network that learns to tell copies from recordings. It teaches; our judges only measure | [learning](learning.md) |
| Gradient | how the loss reacts to each number | [learning](learning.md) |
| LoRA | a small trained correction | [generator](generator.md) |

## The other pages

- [parameters.md](parameters.md): every setting, where it comes from, how to use it.
- [findings.md](findings.md): what we can use, and the mistakes we made on the way.
- [claims.md](claims.md): every important claim, how sure we are, and what would prove it wrong.

**How the numbers are kept honest.** Scripts in `scripts/number_guide/` made every number from saved traces. `check_generator.py` and `check_path.py` compare the text with them. Four reviewers then read the chapters against the code, the sources and as a newcomer; their reports are in `exp_output/number_guide/reviews/path/`. For real runs copy settings from `docs/guides/ace-cover-production-recipe.md`, not from here.
