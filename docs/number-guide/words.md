# Words and caption: how text enters the song

Two texts go into the generator. The **lyrics** say what to sing. The **caption** says how it should sound: "medium swing jazz standard, walking bass, brushes, …". They take different roads.

**Where the numbers come from.** The texts of the take `chiA_s6`, sent through the networks again. The result equals the memory saved in the generator trace (cosine 1.000).

**How sure we are.** Measured, unless marked.

## Words you need

- **Token:** a piece of text with a number. **Tokenizer:** the fixed list of pieces.
- **Embedding:** a table with one row of 1024 numbers per token.
- **Encoder:** layers that let every token look at the others.
- **Memory:** the 356 rows the generator's cross-attention reads.

## You are here

```mermaid
flowchart LR
  S["Written notes"] --> G["Guide singer"] --> M["Mix"] --> E["Sound to latent"] --> C["Codes"] --> D["Generator"] --> A["Latent to sound"] --> J["Judges"]
  W[["WORDS AND CAPTION"]] -->|"356×2048"| D
  style W fill:#ffd54f,stroke:#333,stroke-width:3px
```

```mermaid
flowchart LR
  L["lyrics"] --> T1["269 tokens"] -->|"embedding table only"| E1["269×1024"] -->|"lyric encoder, 8 layers"| O1["269×2048"] --> M["memory<br/>356×2048"]
  K["caption, tempo, key"] --> T2["86 tokens"] -->|"all of Qwen3"| E2["86×1024"] -->|"one matrix"| O2["86×2048"] --> M
  V["voice sample: silence"] --> O3["1×2048"] --> M
```

## Cutting the word

The lyrics are «Бро́сьте пу́льты, бро́сьте флэ́шки…», with a stress mark after each stressed vowel, and э for a hard e. The tokenizer belongs to Qwen3, a language model. It knows pieces, not syllables:

| Token | Number | First numbers of its row |
|---|---|---|
| « фл» | 141316 | 0.015, −0.096, 0.031, 0.048, … |
| «э» | 67406 | 0.051, −0.031, −0.007, 0.019, … |
| stress mark | 53839 | −0.022, −0.050, −0.030, 0.072, … |
| «шки» | 133041 | 0.017, −0.067, 0.005, 0.021, … |

One letter changes the cut:

| Spelling, after another word | Tokens |
|---|---|
| флэ́шки | « фл», «э», stress, «шки» |
| фле́шки | « ф», «ле», stress, «шки» |
| флешки | « фл», «еш», «ки» |

So a stress mark is more than a hint about sound: the model gets *other pieces*.

*In an LLM:* exactly this. It is why language models are bad at counting letters. ACE has the same handicap when it sings.

## The lyrics skip the language model

Only Qwen3's embedding table is used for the lyrics, not its 28 layers. So at this point «фл» has the same row everywhere, with no meaning and no context. The first and the last «флэ́шки» of our song are identical.

Then ACE's own **lyric encoder** starts: 8 layers of self-attention, 405 million numbers. Now tokens look at their neighbours.

![How alike copies of one token stay, layer by layer](img/words-layers.png)

*What to notice: all lines start at 1, because copies of a token are equal. The stress marks drift apart and reach 0.34: each learns whose stress it is. The two «фл» stay at 0.93: same word, same neighbours.*

A test: we changed the word *before*, «пу́льты» into «но́ты». Our «фл» stayed 0.998 the same. So the neighbours fine-tune a token; they do not redefine it.

## The caption goes through the whole language model

The caption is put into a form ("Instruction … Caption … Metas: bpm, time signature, key, length") and passes all layers of Qwen3-0.6B. So here words do depend on each other: the row of " jazz" in "swing jazz standard" and the one in "jazz piano" are only 0.90 alike.

One matrix (2.1 million numbers) brings 1024 numbers to 2048, and the caption joins the memory.

**A sign of the two roads:** in the memory a lyric row has a typical length of 6.2, a caption row 173. The generator evens this out before attention, by bringing keys to a standard length.

**What does the caption do?** In the layers that read the words, only 1-2 % of the attention goes to the caption, and 8 % in the last layer. It still sets voice, instruments and room. It does not set swing (see [the score](score.md)).

## Turn the knob

| Setting | Test | Result |
|---|---|---|
| Stress marks in the lyrics | K = 0, 12 seeds | words 0.36 → 0.57 |
| | K = 2, 8 seeds | 0.75 → 0.76: no difference |
| | blues, K = 3, 8 seeds | 0.23 → 0.30 |
| Neutral caption | an old jazz, 8 seeds | words +0.2 |
| | a blues, 8 seeds | 0.51 → 0.50: no difference |

Stress marks help when ACE is unsure. When the guide already holds the word in place, they do little, and they cost nothing. Settings: [`lyric_mode`](parameters.md#stress-marks-in-the-lyrics), [`caption`](parameters.md#caption).

## The way back

In ACE's training the loss reaches the lyric encoder: loss → generator → keys and content of the seven reading heads → lyric encoder. Qwen3 was taken ready-made; whether ACE's authors trained it further, their report does not say.

A **by-hand** look at the end of the road, the embedding table: only the rows of tokens that occur get a gradient. A rare piece like « фл» gets few lessons in a whole training run, « the» gets millions. This may be one reason why ACE sings English more safely than Russian *(inferred)*. For Chinese and some other scripts the authors turned half of the lyrics
into sound spelling during training, to share lessons between languages. They name Chinese, Japanese and Thai as examples, not Russian *(source)*.

## What we could improve

| Idea | Why | Effort | Status |
|---|---|---|---|
| Respell a word that keeps failing | other pieces, other chances | small | idea; «флэ́шки» is our one case |
| Latin spelling for single words | ACE learned sound spelling for other scripts | small | idea, untested |
| Shuffle test of the stress mark | does it act through its own token or by changing the cut? | small | idea |
| LoRA on the lyric encoder with Russian songs | few lessons for Russian pieces | large | idea, needs data |

Next: [the generator](generator.md), where the memory is read.
