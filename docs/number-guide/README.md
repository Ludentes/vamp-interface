# The number guide: one sung word through every network

A long walk with one word. «флешки» starts as two notes on paper and ends as sound in a finished song. On the way it is numbers: six, then hundreds of thousands, then sixteen bits, then thousands again. We follow them through every step, with the real values, and then backward, the way networks learn.

**For whom:** someone at home with vectors, matrices and derivatives. Machine-learning words and musical words are explained in each chapter. Notes marked *In an LLM* compare with language models.

**The example:** our Russian jazz, take `chiA_s6`. The word is sung at 4.11 s, on G4 and F#4.

## The map

```mermaid
flowchart LR
  S["1. Score<br/>122 notes"] --> G["2. Guide singer<br/>87 M numbers"] --> M["3. Mix<br/>no network"] --> E["4. Sound to latent<br/>84 M"] --> C["5. Codes<br/>210 M"] --> D["7. Generator<br/>1.6 billion"] --> A["4. Latent to sound<br/>84 M"] --> J["8. Judges"]
  E --> D
  W["6. Words and caption<br/>Qwen3 + 405 M"] --> D
  J -. "9. Learning" .-> S
```

| Chapter | What happens to the word | It becomes |
|---|---|---|
| [Score](score.md) | swing, key, seconds | start 4.111 s, 392.0 Hz; then 4.833 s, 370.0 Hz |
| [Guide singer](singer.md) | six speech sounds, a pitch line, a voice | 113 frames × 128 bands, then 57,856 samples |
| [Mix](mix.md) | the band makes room | 1.3 s of stereo sound |
| [Latent](latent.md) | 60 times smaller | about 33 frames × 64 |
| [Codes](codes.md) | only the gist | about 7 codes of 16 bits |
| [Words](words.md) | text into vectors | 4 tokens × 2048 |
| [Generator](generator.md) | noise becomes music in 5 steps | about 33 frames × 64, new |
| [Latent, back](latent.md) | numbers become sound | 1.3 s of stereo sound |
| [Judges](judges.md) | heard, measured, kept or dropped | ф л е ш к и; 0.955 of all words found |
| [Learning](learning.md) | the way back | one push for every number |

**Short on time?** Read the generator chapter and the front table of each other chapter.

## Three things to take away

1. **Words and tune travel on different roads.** The words enter through seven attention heads of 384. Switch them off, and the voice sings our tune without our words.
2. **Most of the song is settled at the first of five steps.** What the guide says there decides nearly everything. So the best place to improve a song is before the generator: score, singer and mix.
3. **No part was trained for our goal.** Each network had its own school. We join them, test the whole, and keep the best takes.

## Ideas, ranked

What we found on the way and could use. Effort is ours, not computer time.

| Rank | Idea | Why it looks good | Effort | Chapter |
|---|---|---|---|---|
| 1 | Push a chosen word harder in the seven reading heads | the heads are proven; lost words are our main fault | small | [generator](generator.md) |
| 2 | Set the melody gate from songs Kirill likes | good songs fail it today | small | [judges](judges.md) |
| 3 | Several guide renders, keep the clearest | two renders differ as much as we could measure | small | [singer](singer.md) |
| 4 | Rounding of the codes as a switch per song | jazz and blues react differently | small, after Kirill's ear | [codes](codes.md) |
| 5 | The authors' per-step correction (DCW) | they switch it on for our model, ComfyUI lacks it | medium | [parameters](parameters.md) |
| 6 | Lost-word alarm from the heads | tells *where*, without a recogniser | medium | [generator](generator.md) |
| 7 | Sing one line again (repaint) | saves a good take with one bad line | medium | [parameters](parameters.md) |
| 8 | Small LoRA on liked takes | the only idea that remembers | large | [learning](learning.md) |

**Tried and closed:** a second look in each step (Heun), twice as many steps, chunk mask 2. All measured, no gain.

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
| A, B, r, α | the two small matrices of LoRA, their rank and volume |
| p, f | pitch as MIDI number, as vibrations per second |

## Words used everywhere

| Word | Meaning | Explained in |
|---|---|---|
| Guide | our rough recording that ACE follows | [singer](singer.md) |
| Cover, take | the finished song; one take per seed | [generator](generator.md) |
| Seed | the number that picks the noise | [generator](generator.md) |
| Latent | compressed sound, 64 × 25 per second | [latent](latent.md) |
| Code, hint | the guide in 16 bits per 200 ms; the same turned back to 64 channels | [codes](codes.md) |
| Token | one item of a list a network reads | [words](words.md) |
| Head | one small search engine inside attention | [generator](generator.md) |
| Mel | picture of sound, 128 bands | [singer](singer.md) |
| dB | loudness as a ratio | [mix](mix.md) |
| Recall | share of our words that were heard | [judges](judges.md) |
| Gradient | how the loss reacts to each number | [learning](learning.md) |
| LoRA | a small trained correction | [generator](generator.md) |

## The other pages

- [parameters.md](parameters.md): every setting, where it comes from, how to use it.
- [findings.md](findings.md): what we can use, and the mistakes we made on the way.
- [claims.md](claims.md): every important claim, how sure we are, and what would prove it wrong.

**How the numbers are kept honest.** Scripts in `scripts/number_guide/` made every number from saved traces. `check_generator.py` and `check_path.py` compare the text with them. For real runs copy settings from `docs/guides/ace-cover-production-recipe.md`, not from here.
