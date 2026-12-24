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

| | Shape | Clock |
|---|---|---|
| **In** | two texts | none: a text has an order, no seconds |
| **Out** | memory, 356 rows × 2048 | none; the generator's heads find the moment |

## Cutting the word

The lyrics are «Бро́сьте пу́льты, бро́сьте флэ́шки…», with a stress mark after each stressed vowel, and э for a hard e. The tokenizer and the text model are Qwen3-Embedding-0.6B: the language model Qwen3, trained further to turn text into vectors *(source: the authors' code)*. It knows pieces, not syllables:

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
| флэшки | « фл», «э», «шки» |

Compare the second row with the third: the stress mark changed the *pieces*, not only the hint about sound. In our own spelling, the first row and the last, it only adds itself.

*In an LLM:* exactly this. It is why language models are bad at counting letters. ACE has the same handicap when it sings.

## The lyrics skip the language model

Only Qwen3's embedding table is used for the lyrics, not its 28 layers. So at this point «фл» has the same row everywhere, with no meaning and no context. The first and the last «флэ́шки» of our song are identical.

Then ACE's own **lyric encoder** starts: 8 layers of self-attention, 405 million numbers. Now tokens look at their neighbours.

![How alike copies of one token stay, layer by layer](img/words-layers.png)

*What to notice: all lines start at 1, because copies of a token are equal. The stress marks drift apart, reach 0.34 after the seventh layer and 0.55 after the last. One more step brings all rows to a similar scale, and there, in what the generator reads, they are only 0.22 alike: each takes on something of its own word *(inferred)*. The two «фл» stay at 0.93, or 0.72 after that last step: same word, other lines around it.*

How much do other words matter? We changed the text and compared the four rows of our word with the originals (1 = same):

| Change | «фл» | «э» | stress mark | «шки» |
|---|---|---|---|---|
| two words before: пу́льты → но́ты | 0.998 | 0.998 | **−0.18** | 0.999 |
| two words before: пу́льты → ка́рты | 0.998 | 0.998 | 1.00 | 0.999 |
| the word before: бро́сьте → си́ние | 0.950 | 0.972 | −0.17 | 0.990 |
| no other words at all | 0.21 | 0.20 | 0.06 | 0.28 |

The letters keep most of themselves when one neighbour changes. **The stress mark may become something unrelated.** As long as other words are around, each change that moves it lands at about the same likeness, −0.12 to −0.18, as if it had two states and jumped between them *(inferred)*. This may matter: a stress mark is the token most heads of the generator stare at. Or it may not: when we emptied that token, the song did not suffer (see [generator](generator.md)). What the jump does to a song is not tested.

## The caption goes through the whole language model

The caption is put into a form ("Instruction … Caption … Metas: bpm, time signature, key, length") and passes all 28 layers of Qwen3. So here words do depend on each other: the row of " jazz" in "swing jazz standard" and the one in "jazz piano" are only 0.90 alike.

One matrix (2.1 million numbers) brings 1024 numbers to 2048, and the caption joins the memory.

**A sign of the two roads:** in the memory a lyric row has a typical length of 6.2, a caption row 173. The generator evens this out for the *keys*, so a long row does not win attention by its length. The *contents* keep their length: a caption row carries about 30 times more than a lyric row.

**What does the caption do?** In the layers that read the words, only 1-2 % of the attention goes to the caption, and 8 % in the last layer. Because its contents are long, this small share still brings an answer about as large as the words' one (0.6 to 1.2 times, layers 2 to 6). Much of it is the same at every moment. The seven heads that read our words almost ignore the caption. It sets instruments and room, as far as we tested, and probably the voice. It does not set swing (see [the score](score.md)).

## Turn the knob

| Setting | Test | Result |
|---|---|---|
| Stress marks in the lyrics (K: how many of the 8 steps we skip by starting from the guide) | K = 0, 12 seeds | words 0.36 → 0.57 |
| | K = 2, 8 seeds | 0.75 → 0.76: no difference |
| | blues, K = 3, 8 seeds | 0.23 → 0.30 |
| Neutral caption (no instruments named) | an old jazz, 8 seeds | words +0.2 |
| | a blues, 8 seeds | 0.51 → 0.50: no difference |

Stress marks helped clearly when ACE had no guide in the start (K = 0). With the guide in the start they did little: the blues row is one early run, and we have not tested a current song. We keep them. Settings: [`lyric_mode`](parameters.md#stress-marks-in-the-lyrics), [`caption`](parameters.md#caption).

## The way back

In ACE's training the loss reaches the lyric encoder: loss → generator → keys and contents of all 384 cross-attention heads → lyric encoder. How much comes through the seven reading heads we have not measured. Qwen3 stays as it was bought: in the code ACE released, its rows are calculated beforehand and get no push *(source)*. Their report does not say whether the first training did the same.

So the lyric encoder must learn what each piece sounds like from the songs it saw. A Russian piece like « фл» was probably seen far less often than « the». This may be one reason why ACE sings English more safely than Russian. It is a guess; we have no counts. For Chinese and some other scripts the authors turned half of the lyrics
into sound spelling (Latin letters, written as they sound) during training, to share lessons between languages. They name Chinese, Japanese and Thai as examples *(source)*. Whether Russian was included they do not say.

## What we could improve

| Idea | Why | Effort | Status |
|---|---|---|---|
| Respell a word that keeps failing | other pieces, other chances | small | idea; «флэ́шки» is our one case |
| Latin spelling for one word | ACE learned sound spelling for other scripts | small | weak idea: whole lyrics in Latin letters with accents lost many words without a guide (0.72 → 0.40); one word in a cover is untested |
| Does the jump of the stress mark hurt? | the most watched token changes with a word two places away | small: two texts, 8 seeds | new, found by the review |
| Shuffle test of the stress mark | does it act through its own token or by changing the cut? | small | idea |
| LoRA on the lyric encoder with Russian songs | few lessons for Russian pieces | large | idea, needs data |

## Sources

- ACE-Step 1.5: arXiv 2602.00744, sections 2.3 and 3.2; the authors' code (`conditioning_embed.py`, `preprocess_lyrics.py`), saved under `docs/research/sources/2026-12-20-conditioned-vocal/`.
- Qwen3: arXiv 2505.09388; Qwen3 Embedding: arXiv 2506.05176. ComfyUI: `comfy/text_encoders/ace15.py`.
- Stress and Latin spelling: `exp_output/ace_stress/report.md`, `exp_output/ace_ru_cover/report.md`, `docs/research/2026-12-22-fundamentals-acceptance-covers.md`; captions: `docs/research/2026-12-22-ace-cover-input-math.md`.
- Neighbour and caption tests: `exp_output/number_guide/reviews/path/maths-b/`, `probe_lyrics.py`, `probe_more.py`, `probe_caption.py`.

Next: [the generator](generator.md), where the memory is read.
