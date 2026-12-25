# The generator: from noise to a sung word

A chapter of the [number guide](README.md). We follow one sung word, «флешки», through ACE's generator: first forward, as it is made, then backward, as the generator learns.

**Where the numbers come from.** One take of our Russian jazz (`chiA_s6`), made again with every number saved. It is a close twin of the take you heard, not an exact copy. «флеш» is sung on G4 with
its vowel at 4.11 s. «ки» follows one semitone lower, on F#4, with its vowel at 4.83 s.

**How sure we are.** Numbers are measured unless the text says otherwise. *(source)* means the model's authors or a paper say so, *(inferred)* means we conclude it but did not test it. `claims.md` lists every important claim with its
evidence.

## Words you need

- **ACE:** the music generator. **Guide:** our rough recording with the right notes and timing, sung by a synthetic singer, **CHiAKi**. **Cover:** the finished song ACE makes from the guide.
- **Take:** one finished result. **Seed:** the number that chooses the random noise. A new seed gives a new take.
- **Latent:** a compressed recording: 64 numbers, 25 times a second. **Channel:** one of the 64.
- **Codes:** the guide rounded to a small set of values. **Hints:** the codes turned back into 64 channels. Both have their own chapter.
- **Token:** one item in a list the network reads. A **sound token** is 80 ms of music. A **word token** is a piece of text, often one to three letters: «флэ́шки» is «фл», «э», the stress mark, «шки».
- **Layer:** one round of processing. There are 24, one after another. We count layers and heads from 0, as the code does.

## You are here

```mermaid
flowchart LR
  S["Written notes"] --> G["Guide singer"] --> M["Mix"] --> E["Sound to latent"] -->|"1640×64"| C["Codes"]
  C -->|"hints 1640×64"| D[["THE GENERATOR"]]
  E -->|"1640×64"| D
  W["Words and caption"] -->|"356×2048"| D
  D -->|"1640×64"| A["Latent to sound"] --> J["Judges"]
  style D fill:#ffd54f,stroke:#333,stroke-width:3px
```

The song is 65.6 seconds, so 65.6 × 25 = 1640 frames.

| In | Shape | What it is |
|---|---|---|
| state `x` | 1640 × 64 | the song while it is being made |
| hints | 1640 × 64 | which notes, when |
| mask | 1640 × 64 | all ones: "make every frame" |
| memory | 356 × 2048 | 269 word tokens, 1 voice token (silence for us), 86 caption tokens |
| time `t` | 1 | how noisy the state is: 1 is pure noise, 0 is music |

**Out:** a velocity `v`, 1640 × 64: which way to move the state.

## The idea: walk from noise to music

**Flow matching** teaches a network which way to move. ACE uses the simplest version: a straight line between one noise and one song *(source)*.

$$x_t = t\cdot noise + (1-t)\cdot music \qquad v = noise - music$$

**By hand.** Noise is 4, music is 1. The velocity is 4 − 1 = 3. Halfway, at t = 0.5, the state is 0.5·4 + 0.5·1 = 2.5. Walk the rest: 2.5 − 0.5·3 = 1. We arrive at the music.

When we generate, nobody knows the music, so the network guesses `v`. Each **Euler step** moves a little along the guess:

$$x_{next} = x + (t_{next} - t)\cdot v$$

`t` goes down, so the bracket is negative. That minus sign turns us towards the music. The real path can bend, because the guess changes at every step.

```mermaid
flowchart LR
  N["start: noise + guide<br/>1640×64"] --> X["state x"] --> G["network<br/>24 layers"] -->|"v, 1640×64"| E["Euler step"] -->|"new state, 5 times"| X
  E -->|"after step 5"| F["final latent<br/>1640×64"]
```

*In an LLM:* the text grows one token at a time, and a finished token stays. Here all 820 sound tokens exist from the start and become clearer together, five times over.

### Our start: 83 % noise, 17 % guide

The full walk has 8 steps, at t = 1, 0.955, 0.9, **0.833, 0.75, 0.643, 0.5, 0.3**, and then 0. We skip the first three. The number of skipped steps is **K**, here K = 3. We can skip them because we do not start from pure noise: the starting state
is 0.833 of noise plus 0.167 of the guide's latent. So the melody is already in there, faintly.

**Real numbers.** The word covers about 33 frames (1.3 s × 25). Take frame 108 (4.32 s), channel 0. The noise is −1.676, the guide −0.717:

0.833·(−1.676) + 0.167·(−0.717) = −1.516

Now the five steps:

| Step | t | state x | velocity v | next t | x + (next t − t)·v |
|---|---|---|---|---|---|
| 1 | 0.833 | −1.516 | −0.266 | 0.750 | −1.494 |
| 2 | 0.750 | −1.492 | 0.200 | 0.643 | −1.513 |
| 3 | 0.643 | −1.516 | 0.453 | 0.500 | −1.581 |
| 4 | 0.500 | −1.578 | 0.633 | 0.300 | −1.705 |
| 5 | 0.300 | −1.711 | 1.086 | 0 | −2.037 |

The final latent holds −2.033. Each row's answer is the next row's state. The small differences come from rounding: the model calculates with short 16-bit numbers.

![The word's 64 latent channels after every step](img/state-steps.png)

*Red and blue are opposite signs, white is near zero. What to notice: grain turns into stripes. A stripe is a channel that stays steady while the sound stays steady. Some change between «флеш» and «ки».*

### What each step decides

At any step we can ask: "if you had to finish now, what would the song be?" The answer is the **guess**: x − t·v. It is the state with the noise taken away. So it looks finished long before the state does.

**Cosine** measures how alike two long lists of numbers are: 1 is the same, 0 is unrelated.

| Step | t | guess vs the finished song | guess vs the guide |
|---|---|---|---|
| 1 | 0.833 | 0.935 | 0.606 |
| 2 | 0.750 | 0.969 | 0.588 |
| 3 | 0.643 | 0.988 | 0.570 |
| 4 | 0.500 | 0.997 | 0.559 |
| 5 | 0.300 | 1.000 | 0.550 |

The last 1.000 is true by definition: the last step walks all the way to the guess.

Is 0.935 a lot? Compare: the first guess against finished takes from *other seeds* gives only 0.63 to 0.64. The song against itself, shifted by a few seconds, gives 0.24 to 0.29. So after one step this take already looks like itself and not like its sisters. **Most of the song is settled at the first
step.** Single words follow: around each of the 64 sung words the first guess is 0.88 to 0.98 like the end. This says the *sound* there is mostly fixed. It does not say that a listener would already understand the word.

### Control: how much guide in the start

A larger K keeps more of the guide. Measured on another Russian song of ours, 8 seeds:

| Start | Guide in the start | Notes hit | Words recognised | Lines skipped, all 8 takes | Likeness to the guide's band |
|---|---|---|---|---|---|
| K = 2 | 10 % | 92.1 % | 86.8 % | 16 | 0.855 |
| K = 3 | 17 % | 98.4 % | 92.7 % | 4 | 0.875 |

In this song K = 3 holds tune and words better and copies a little more of the guide's band. In the English version the notes gain as much, the words hardly change (95.0 → 95.6 %). By the rule we had fixed before the test, K = 2 stayed the default: K = 3 missed one check in each song by a little. **Since 2026-12-23 we use K = 3 all the same**, for its better numbers. That goes against our own rule, and Kirill has not judged the blind pairs yet. And on our first blues and jazz, where the guide's band covered the voice, neither K saved the words. To hear it: `exp_output/music_symbolic/finals/mp3_k3_ab/` has pairs with hidden labels. All other settings are in `parameters.md`.

## Inside one step

```mermaid
flowchart TB
  X["state 1640×64"] --> P
  H["hints 1640×64"] --> P
  K["mask 1640×64"] --> P["join: 1640×192"]
  P -->|"two frames become one token"| T0["820 sound tokens × 2048"]
  T0 --> L1
  subgraph LAY["one layer, 24 times. In and out: 820×2048"]
    L1["self-attention: sound looks at sound"] -->|"820×2048"| L2["cross-attention: sound looks at words"] -->|"820×2048"| L3["feed-forward: each token alone"]
  end
  T["time t"] -. "volume of L1 and L3" .-> LAY
  MEM["memory 356×2048"] --> L2
  L3 --> O["velocity 1640×64"]
```

- **Self-attention** lets sound look at sound. This is where the parts can agree: if the bass plays G, the voice and the piano nearby should fit it. Even layers look at most 128 tokens (10 s) to each side, odd layers at the whole song.
  So a last verse can match the first one *(inferred)*.
- **Cross-attention** brings in the words. We work through it below.
- **Feed-forward** changes each token alone. Most of the learned numbers live here: 37.7 million of a layer's 62.9 million.
- **Residual.** Each block *adds* its answer to the token, like a note in the margin. The original text stays. This matters again on the way back.

*In an LLM:* the layer is built the same way, with self-attention, feed-forward and residuals. Two things are extra here: cross-attention to the words, and the volume knob below. And our sound tokens may look ahead in time; an LLM's tokens may only look back.

**Time as a volume knob.** `t` gives every layer a shift, a scale and a gate for self-attention, and the same three for feed-forward:

- before the block: token·(1 + scale) + shift
- after the block: answer·gate, then add it to the old token

**By hand.** Token 2, scale 0.5, shift 1: the block sees 2·1.5 + 1 = 4. It answers 3. With gate 0.1 we add 0.3, so the new token is 2.3. Gate 0 would switch the block off.

**For real**, layer 3, first step, typical sizes of shift, scale and gate: 0.13, 12.5, 1.19 for self-attention and 0.18, 4.6, 1.07 for feed-forward. Cross-attention has no such knob: `t` does not turn the words up or down.

## One attention head, with real numbers

A **head** is a small search engine. The sound token asks a question, the **query** `q`. Every word token shows a label, the **key** `k` (not a musical key), and holds **content** `c` (books call it the *value*). The better the question fits the label, the more content is copied.

Three learned matrices make them: q from the sound token, k and c from the word token. The query of 2048 numbers is cut into 16 heads of 128 numbers. Each head searches alone. A fourth matrix, the output matrix, mixes the 16 answers.

$$score_i = \frac{q\cdot k_i}{\sqrt{128}} \qquad w_i = \frac{e^{score_i}}{\sum_j e^{score_j}} \qquad answer = \sum_i w_i\,c_i$$

The middle formula is **softmax**: it turns any scores into shares that add up to 100 %. Small `w` is a share. Later, big `W` is a matrix.

**By hand.** Query (1, 2). Keys: a = (2, 1), b = (0, 1). Products: 4 and 2. Two numbers per vector, so divide by √2: 2.83 and 1.41. Softmax: 80 % and 20 %. Content: a holds (1, 0), b holds (0, 1). The answer is 0.80·(1, 0) + 0.20·(0, 1) = (0.80, 0.20).

**For real.** Layer 3, head 10, first step, the sound token at 4.32 s, in the middle of «флеш». Each vector has 128 numbers. Here are the first eight, after the model has brought queries and keys to a standard length:

```text
query   q      0.488 -0.107 -0.766  1.336  0.285 -0.018 -0.809  0.965 ...
key  « фл»     0.301 -0.637 -1.773 -1.281  0.457 -0.131  0.809  0.295 ...
key  «э»       0.438 -0.166 -1.398 -1.320 -1.594  0.002  0.076 -0.157 ...
key  « б»     -0.531 -0.445 -0.190 -1.086 -0.455 -0.258  2.062 -0.824 ...
key  stress ´  0.809 -1.539 -1.156  0.375 -1.109  1.023 -0.250  2.109 ...
```

| Word token | q·k, all 128 products | ÷ √128 | e^score | share |
|---|---|---|---|---|
| « фл» of «флэ́шки» | 168.82 | 14.922 | 3,023,007 | 71.9 % |
| «э» of «флэ́шки» | 148.13 | 13.093 | 485,333 | 11.6 % |
| « б» of «бро́сьте» | 142.58 | 12.602 | 297,226 | 7.1 % |
| « пу» of «пу́льты» | 137.56 | 12.159 | 190,820 | 4.5 % |
| the stress mark | 57.18 | 5.054 | 157 | 0.0 % |

All 356 values of e^score add up to 4,202,926. So «фл» gets 3,023,007 / 4,202,926 = 71.9 %.

Now the content. The first four of 128 numbers:

```text
content « фл»   0.516  1.242 -1.500  0.320 ...
content «э»    -1.422  0.867 -2.109  0.199 ...
content « б»    1.117  3.750  0.232 -0.520 ...
content « пу»  -1.773  1.156 -1.305 -1.125 ...
```

First number of the answer: 0.719·0.516 + 0.116·(−1.422) + 0.071·1.117 + 0.045·(−1.773) = 0.206. The head gives 0.194. The other 352 tokens share the remaining 4.9 % and make the difference. The answer starts (0.194, 1.333, −1.385, 0.158, …).

![Which word token the head reads, every 80 ms](img/attention-word.png)

*What to notice: the staircase. The head spells the word while it is sung: те (the end of «бро́сьте»), фл, э, шки, всё.*

**The head is a little late.** The vowel starts at 4.11 s, but at 4.32 s the head still reads mostly «фл». Over the five steps it moves on: «фл» gets 72, 69, 55, 42, 32 %, and «э» gets 12, 21, 36, 49, 53 %. Why it starts late is an open question (`findings.md`).

**How does it find the place?** The authors' report mentions no timing labels, so the model seems to have learned this alone. In our song it finds the place mostly from the bit of guide in the start. We took parts away and looked at the share on the sung word:

| What the generator gets | Layer 3 head 10 | Layer 5 head 9 |
|---|---|---|
| guide in the start, and hints | 76 % | 76 % |
| guide in the start, silent hints | 35 % | 56 % |
| silence in the start, hints kept | 3 % | 1 % |
| neither | 1 % | 1 % |

That may be one reason why K = 3 keeps words better than K = 2 *(inferred)*. A limit: ACE never sees silence in the start in our work, so part of the fall to 3 % may be confusion. Two heads, one take, one step.

### Seven heads read the words

The generator has 24 × 16 = 384 such heads. **Seven of them follow the sung words closely**, in layers 2 to 6. In Russian almost no others do.

![Where all 384 heads look](img/all-heads.png)

*What to notice, left: seven bright cells. Right: most heads give 10 to 25 % to one favourite token. For 289 of the 384 it is, averaged over the song, the same one, a stress mark. Six of the seven reading heads are among them: they rest there too, but turn to each word while it is sung.*

Looking is not proof of needing. So we switched the seven off (their answers become 0) and made the same 8 takes again, for three songs. As a control we switched off the seven *strongest other* heads in the same layers instead:

| Song | Words recognised: normal | strong others off | **the seven off** | Notes right: normal | strong others off | **the seven off** | same notes, shuffled |
|---|---|---|---|---|---|---|---|
| Russian jazz | 94 % | 90 % | **0 %** | 88 % | 89 % | 87 % | 17 % |
| Russian blues | 89 % | 89 % | **3 %** | 87 % | 87 % | 84 % | 21 % |
| English jazz | 91 % | 89 % | **14 %** | 88 % | 87 % | 88 % | 16 % |

*Medians of 8 seeds. "Notes right": the sung pitch is within half a semitone of our score. The last column shows what a wrong tune would get. Tune numbers measured again on 2026-12-25, after the pitch reader became repeatable; they moved by a point at most.*

**The words come in through these seven heads. The tune does not.** Without them a voice still sings our melody, in nonsense syllables or in words of its own. The recogniser wrote down for the English song: "did i get so lost in your dream". Its few "right" words are mostly chance hits. The takes also have more clicks (1 → 6.5 in the
Russian jazz), so switching heads off is a test, not a recipe.

One limit: in English the list fits less well. Layer 4 head 3 finds the right word less often there than four heads that are not among the seven.

Listen: `exp_output/fundamentals_acceptance/listen_2026-12-24_heads_off/`.

*In an LLM:* attention heads work with the same formula, and there too a few heads do one clear job. An LLM's heads look back at the text so far. Ours look across, from sound to words.

### Where the other heads look

Layer 2 head 4 is a good example. On average 46 % of its attention sits on the stress mark in the first «флэ́шки» (from 7 % to 78 %), and it does not follow the words:

![A head that follows and a head that stares](img/attention-two-heads.png)

*What to notice, left: the head climbs through the text. The two faint lines are the first and the last verse. They share words, so the head glances at both copies. Right: the brightest line is the stress mark, the weaker ones are mostly punctuation.*

Softmax must give away 100 %, even when a head has nothing to add. So many heads lean on a token with little content: what head 4 could copy from the stress mark is 0.60 long, against 10.04 for a typical token. The same happens in language models, where it is called an **attention sink** *(source)*. In our
blues the favourite is a full stop, in English a comma.

Little content is not the whole cause. When we shortened other tokens to the same length, no head moved to them: the key attracts, the small content makes it harmless. And the song does not miss it: with this token's content set to zero, 92 % of the words were recognised instead of 94 %, no more than chance.

## The way back: how the generator learns

### The loss

Take a finished song, mix in noise at a random `t`, ask for the velocity, and compare it with the true one:

$$L = \frac1N\sum\,(v - target)^2 \qquad target = noise - music \qquad N = 1640\cdot64 = 104{,}960$$

We ran one real training example, with our own take as the song. At t = 0.5 the loss was **0.624**. For scale: a network that always answers 0 would get 1.92. The loss cannot reach 0, because nobody can tell exactly which part of a mix was noise.

The song is one the model made itself, so there is little new to learn from it. A real recording would give other numbers, probably larger.

*In an LLM:* the loss compares the predicted chances for the next token with the real next token (cross-entropy). Ours compares two lists of numbers (squared error). Everything after the loss works the same way.

### Sending the blame back

The **gradient** says for every number in the network: if you grew a little, would the loss rise or fall, and how fast? It is found from the end to the beginning, one block at a time. The rule for passing it through a block is the **chain rule**: multiply the push that arrives by how strongly this block's output reacts to its input. This is **backpropagation**.

```mermaid
flowchart LR
  h["sound token h<br/>2048"] -->|"q = W·h"| q["query q<br/>16×128"] --> s["scores<br/>356"] --> w["shares w<br/>356"] --> o["answer<br/>128"] --> v["velocity v<br/>1640×64"] --> L(("loss L<br/>1"))
  L -.->|"2(v − target)/N"| v
  v -.-> o -.-> w -.->|"w(1 − w)"| s -.->|"k / √128"| q
  q -.->|"push × h"| W["gradient of W<br/>2048×2048"]
```

*Solid arrows: the way forward. Dotted: the push on the way back.*

**By hand.** Take the small head from before: shares 0.80 and 0.20. We want it to choose a, so the target share is 1.

1. Loss = ½(0.80 − 1)² = 0.02.
2. Push on the share: 0.80 − 1 = −0.20.
3. Through softmax: a share reacts to its own score by w(1 − w) = 0.80·0.20 = 0.16. So score a gets −0.20·0.16 = −0.032. Raising one score lowers the other share, so score b gets +0.032.
4. Through the keys: (−0.032·(2, 1) + 0.032·(0, 1)) / √2 = (−0.045, 0). This is the push on the query.
5. We step *against* the push, so the query's first number grows. That is where key a is big and key b is not. Next time the head finds a more easily.

**For real,** the same path with bigger lists:

- **At the output** the push is 2(v − target)/N. The bigger the miss, the bigger the push.
- **Through the layers** it has a clear road. Because every block only adds to the token, the push also runs straight past all 24 layers.
- **Through softmax,** «фл» at 71.9 % reacts by 0.719 · 0.281 = 0.202. At 99 % it would be 0.0099. So a head that is sure where to look hardly changes *where it looks*. It can still learn *what it copies*, because that path does not go through w(1 − w). It is only one factor: in our example head 10, the surest in its layer, still got
  7.9 % of the query gradient. An even split over 16 heads would be 6.25 %.
- **At a matrix,** q = W·h, the gradient is the sum over all 820 sound tokens of (push on q) × (h).

Our matrix makes the queries in layer 3: 2048 × 2048 numbers. Its size (square root of the sum of squares) is 107.2. The gradient's size is 0.0093.

### LoRA: train a small correction, not the matrix

The matrix has 4.2 million numbers. **LoRA** freezes it and learns a thin correction from two small matrices:

$$y = W h + \frac{\alpha}{r}\,B\,(A\,h) \qquad A: r\times2048 \quad B: 2048\times r$$

`r` is the **rank**: how many directions the correction can use. A direction is one column times one row, the simplest possible matrix. A starts random and B starts at zero, so at first nothing changes.

**By hand.** W = identity, h = (1, 2), so y = (1, 2). We want (2, 2). Rank 1, α = 1, A = (0.5, 0.5), B = (0, 0). Loss = half the squared miss = 0.5 (the half only removes a 2 later).

- The push at the output: y − target = (−1, 0). The full gradient is push × h = [[−1, −2], [0, 0]].
- The gradient of B is that times A: (−1·0.5 − 2·0.5, 0) = (−1.5, 0). The gradient of A is 0, because B is still zero.
- New B = old B − step · gradient. With step 0.4: 0 − 0.4·(−1.5) = 0.6, so B = (0.6, 0). The correction B·A = [[0.3, 0.3], [0, 0]].
- New y = (1 + 0.3·1 + 0.3·2, 2) = (1.9, 2). The loss fell from 0.5 to 0.005. From now on A learns too.

**For real:** rank 8, α = 16, on the matrix above. The same rules hold. A's gradient is exactly 0. We stepped along B's gradient with four sizes (**learning rate** 1, 10, 100, 1000: the number the gradient is multiplied by):

| Size of the correction, % of W | Loss change promised by the gradient | Loss change measured |
|---|---|---|
| 0.058 % | −0.00003 | −0.00003 |
| 0.58 % | −0.00030 | −0.00030 |
| 5.8 % | −0.0030 | −0.0029 |
| 58 % | −0.030 | **+0.466** |

![The gradient is concentrated, and too big a step breaks the model](img/gradient.png)

*Right picture: every mark is ten times the one before. What to notice: the gradient keeps its promise for small steps and breaks it badly for a huge one. That is why the learning rate matters. (Measured in 32-bit. In the 16-bit arithmetic we generate with, changes below about 0.0001 are lost in rounding.)*

*Left picture: one direction holds 64 % of the gradient, 8 hold 83 %, 64 hold 97 % (counted in squared size).* This fits the idea that a thin correction can be enough, but it does not prove it. It is one song and one step. LoRA starts from random directions and has to find the good ones: our random A caught 0.3 % of this gradient.
In published tests on code and maths, full training needed far more directions *(source)*.

*In an LLM:* this is the same LoRA, with the same formula and usually the same four matrices.

**Size for our generator.** The released trainer corrects four matrices (query, key, content, output) in both attentions of all 24 layers. Query and output: 2048 + 2048 = 4096 numbers each per unit of rank. Key and content: 2048 + 1024 = 3072 each, because two heads share one key and one content. Together 14,336. Times 2 attentions, times 24
layers: 688,128.

| Where | rank 8 | rank 64 | share of the generator, rank 64 |
|---|---|---|---|
| all 24 layers, both attentions | 5.5 M | 44.0 M | 2.8 % |
| cross-attention, layers 2–6 only | 0.6 M | 4.6 M | 0.3 % |

**The half-strength trap.** The trainer writes A and B to one file and α to another. ComfyUI reads only the first. Without α it multiplies the correction by 1 instead of α/r. The trainer's usual settings have α/r = 2, so such a LoRA works at half strength. Set the strength to 2 in ComfyUI, or write α into the file. *(Read from the code. We have not trained a LoRA yet.)*

**What a LoRA could change here** *(inferred)*: the voice, the style, habits such as phrasing or swing, perhaps how strongly words are read. It will not know our melody: exact notes and timing still come from the guide. But ACE can also invent notes by itself, so check the melody after training.

### How ACE itself was trained

From the authors' report (arXiv 2602.00744), in order:

1. **Flow matching**, the loss above: about 20 million music samples, then 17 million for tasks such as covers and repainting, then 2 million selected ones.
2. **Distillation**, from 50 steps down to 8. A fast student learns from the slow model in two ways. One signal pushes it to follow the words and the caption more strongly, so that few steps are enough. The authors of the method say this does most of the work. The other compares the slow model with a model of the student's own songs and keeps
   training stable (*distribution matching*). A second network, which tries to tell real from generated, sharpens the sound.
3. **Rewards.** Word attention that covers every word, moves forward and is strong earns a reward: the staircase you saw. **Our model did not get this step.** The model card marks it "no RL" and lists the rewarded version as "to be released".

**What this means for us.** There are two released LoRA trainers, and both use only the first loss. Our model has been through the second stage. So a LoRA may pull it back a little towards the slow, less sharp model *(inferred; users of a similar fast image model report this)*. Listen for dullness. One way round, which works for image models: train the LoRA on ACE's
slow model and load it into the fast one.

### Where the gradient cannot go

It flows from the latent back to any matrix here. It does not flow through our score rules, the guide singer's sampler, or "did the recogniser hear the word". The rounding to codes needs a trick (see the codes chapter). For such things we can only make several takes and keep the best, which is what our eight seeds do, or reward the model for good takes.

## What we could improve

| Idea | Basis | Next step |
|---|---|---|
| Watch the seven reading heads to catch a lost word without a recogniser | the heads are needed (measured, three songs); the alarm is inferred | first test on takes we have: does low attention predict a lost word? In covers with a carved band ACE's own word score saw nothing wrong while words were lost, so it may catch skipped lines only |
| Push a chosen word harder in those seven heads | guess; done in image models. Against it: «Умка» already gets much attention (0.61) and is lost in 5 of 8 takes | the same test first; without a link there is nothing to push |
| Drop bad takes after the first step | inferred; done in image models | first check that a lost word already shows after one step |
| A words-only LoRA in layers 2–6 | inferred | needs training pairs. One matrix on one song took 9.8 GB in 16-bit, 11 GB in 32-bit |
| A voice without our words: scat chorus or intro | by-product of the head test; more clicks | Kirill's ear |
| Make covers repeatable | **done** 2026-12-24 | `--jitter off` is the default |

More ideas, and the mistakes we made on the way: `findings.md`. The ranked list: [README](README.md#ideas-ranked). Settings nobody has turned: `parameters.md`.

## Sources

- Model code: ComfyUI `comfy/ldm/ace/ace_step15.py`. Trainers: ACE-Step-1.5 `acestep/training/trainer.py` and `acestep/training_v2/fixed_lora_module.py`. Model card: Hugging Face `ACE-Step/acestep-v15-turbo`.
- ACE-Step 1.5 report 2602.00744; flow matching 2210.02747; rectified flow 2209.03003; DMD2 2405.14867; decoupled DMD 2511.22677 (what really drives distillation); DiffusionNFT 2509.16117 (rewards).
- LoRA 2106.09685; how low-rank full training really is 2405.09673. Attention sinks 2309.17453, 2410.10781. Early decisions in fast image models 2503.10637, 2508.15773. Pushing one word in an image model 2208.01626.
- Saved copies: `docs/research/sources/2026-12-24-number-guide/`. Every quoted number: `exp_output/number_guide/chiA_s6/quoted.json`, checked by `scripts/number_guide/check_generator.py`.
