# The generator: from noise to a sung word

Pilot chapter of the number guide. We follow «флешки» through ACE's generator, forward and then backward.

**Where the numbers come from.** Our Russian jazz, CHiAKi guide, take `chiA_s6`, re-run with every tensor saved (`scripts/number_guide/trace_generator.py`). The re-run is a close twin of the take
you heard, not a copy (correlation 0.95); the reason is in `findings.md`. The word is sung from about 4.0 to 5.3 s: «флеш» on G4, vowel at 4.11 s, then «ки» on F#4, vowel at 4.83 s.

## You are here

```mermaid
flowchart LR
  S[Score] --> G[Guide singer] --> M[Mix] --> E[Sound to latent] --> C[Codes]
  C --> D[[THE GENERATOR]]
  E --> D
  W[Words and caption] --> D
  D --> A[Latent to sound] --> J[Judges]
  style D fill:#ffd54f,stroke:#333,stroke-width:3px
```

| In | Shape | What it is |
|---|---|---|
| state `x` | 1640 × 64 | the song as it is being made: 64 numbers, 25 times a second |
| hints | 1640 × 64 | the guide, squeezed through codes: which notes, when |
| mask | 1640 × 64 | all ones: "make every frame" |
| memory | 356 × 2048 | 269 lyric tokens, 1 voice token (silence for us), 86 caption tokens |
| time `t` | 1 | how noisy the state is, from 1 (pure noise) to 0 (music) |

**Out:** a velocity `v`, 1640 × 64: which way to move the state.

## The idea: walk from noise to music

A **latent** is a compressed recording. **Flow matching** says: draw a straight line from noise to music, and learn the direction of travel.

$$x_t = t\,\varepsilon + (1-t)\,x_{music} \qquad v = \varepsilon - x_{music}$$

**By hand.** Noise is 4, music is 1. The velocity is 4 − 1 = 3. Halfway, at t = 0.5, the state is 0.5·4 + 0.5·1 = 2.5. Walk the rest: 2.5 − 0.5·3 = 1. We arrive at the music.

At generation time nobody knows the music, so the network guesses `v` from the state, the hints and the words. Each **Euler step** moves a little along the guess:

$$x_{next} = x + (t_{next} - t)\,v$$

### Our start: 83 % noise, 17 % guide

The full walk has 8 steps, spaced by a "shift" of 3 that spends more of them at high noise: $t = 3u/(1+2u)$, with $u = 1 - k/8$. We skip the first three (K = 3) and start at
$t = 3\cdot0.625/(1+2\cdot0.625) = 0.833$. So the starting state is 0.833 of noise plus 0.167 of the guide's latent.

**Real numbers.** One of the word's 33 or so frames: frame 108 (4.32 s), channel 0. The guide holds −0.717 there. The five steps:

| Step | t | state x | velocity v | next t | x + (next t − t)·v |
|---|---|---|---|---|---|
| 1 | 0.833 | −1.516 | −0.266 | 0.750 | −1.494 |
| 2 | 0.750 | −1.492 | 0.200 | 0.643 | −1.513 |
| 3 | 0.643 | −1.516 | 0.453 | 0.500 | −1.581 |
| 4 | 0.500 | −1.578 | 0.633 | 0.300 | −1.705 |
| 5 | 0.300 | −1.711 | 1.086 | 0 | −2.037 |

The final latent holds −2.033. Each row's answer is the next row's state, up to the rounding of 16-bit numbers.

![The word's 64 latent channels after every step](img/state-steps.png)

*What to notice: grain turns into stripes. Each row is one channel over the word; long stripes are the held vowels.*

### What each step decides

At any step we can ask "if you stopped now, what would the song be?": $x_{guess} = x - t\,v$. **Cosine** measures how alike two long vectors point: 1 is the same direction, 0 is unrelated.

| Step | t | guess vs the finished song | guess vs the guide |
|---|---|---|---|
| 1 | 0.833 | 0.935 | 0.606 |
| 2 | 0.750 | 0.969 | 0.588 |
| 3 | 0.643 | 0.988 | 0.570 |
| 4 | 0.500 | 0.997 | 0.559 |
| 5 | 0.300 | 1.000 | 0.550 |

The song is nearly decided at the first step. The later steps polish, and move slowly away from the guide.

**Control.** K sets how much guide is in the start. K = 2 means 10 % guide and one more step at high noise. On our Russian songs K = 3 keeps melody and words better
(`docs/guides/ace-cover-production-recipe.md`). The other controls are the shift, the number of steps, and how many steps see the hints (all of them, for us).

## Inside one step

```mermaid
flowchart TB
  X["state 1640×64"] --> P
  H["hints 1640×64"] --> P
  K["mask 1640×64"] --> P["join: 1640×192, then pair the frames: 820 tokens × 2048"]
  P --> L1
  subgraph LAY["one layer, 24 times"]
    L1["self-attention: sound looks at sound"] --> L2["cross-attention: sound looks at words"] --> L3["feed-forward: each token thinks alone"]
  end
  T["time t"] -. "turns the volume of each block" .-> LAY
  MEM["memory 356×2048"] --> L2
  L3 --> O["velocity 1640×64"]
```

- **Tokens.** Two frames become one token of 2048 numbers, 80 ms long. The song is 820 tokens; our word covers about 17.
- **Self-attention** keeps the music consistent: beat, chord, the singer's voice. Even-numbered layers look at most 128 tokens (10 s) either way, odd ones at the whole song. That is how a verse can match the
  verse before it.
- **Cross-attention** brings in the words. We work it by hand below.
- **Feed-forward** is where most numbers live: 37.7 M of a layer's 62.9 M.
- **Time as a volume knob.** `t` becomes six vectors per layer: a shift, a scale and a gate for self-attention, and the same for feed-forward. For layer 3 at the first step their typical sizes are 0.13, 12.5, 1.19
  and 0.18, 4.6, 1.07. Cross-attention has no such knob: words come in at the same volume at every noise level.
- **Residual.** Each block *adds* its answer to the token and never replaces it. This matters again on the way back.

## One attention head, with real numbers

A **head** is a small search engine. The sound token asks a question (**query**). Every word token shows a label (**key**) and holds content (**value**). The match between question and label decides how much content is copied.

$$score_i = \frac{q\cdot k_i}{\sqrt{128}} \qquad w_i = \frac{e^{score_i}}{\sum_j e^{score_j}} \qquad out = \sum_i w_i\,v_i$$

The fraction in the middle is **softmax**: it turns any scores into shares that add up to 100 %.

**By hand.** Query (1, 2). Keys: a = (2, 1), b = (0, 1). Products: 4 and 2. Divide by √2: 2.83 and 1.41. Softmax: 80 % and 20 %.

**For real.** Layer 3, head 10, first step, the token at 4.32 s, in the middle of «флеш». Each vector has 128 numbers; here are the first eight.

```text
query   q      0.488 -0.107 -0.766  1.336  0.285 -0.018 -0.809  0.965 ...
key  « фл»     0.301 -0.637 -1.773 -1.281  0.457 -0.131  0.809  0.295 ...
key  «э»       0.438 -0.166 -1.398 -1.320 -1.594  0.002  0.076 -0.157 ...
key  « б»     -0.531 -0.445 -0.190 -1.086 -0.455 -0.258  2.062 -0.824 ...
key  stress ´  0.809 -1.539 -1.156  0.375 -1.109  1.023 -0.250  2.109 ...
```

| Lyric token | q·k, all 128 products | ÷ √128 | e^score | share |
|---|---|---|---|---|
| « фл» of «флэ́шки» | 168.82 | 14.922 | 3,023,007 | 71.9 % |
| «э» of «флэ́шки» | 148.13 | 13.093 | 485,333 | 11.6 % |
| « б» of «бро́сьте» | 142.58 | 12.602 | 297,226 | 7.1 % |
| « пу» of «пу́льты» | 137.56 | 12.159 | 190,820 | 4.5 % |
| the stress mark | 57.18 | 5.054 | 157 | 0.0 % |

All 356 values of e^score add up to 4,202,926. The head copies 71.9 % of «фл», whose value starts (0.516, 1.242, −1.500, 0.320), adds the rest in proportion, and gets (0.194, 1.333, −1.385, 0.158, …).

![Which letters the head reads, every 80 ms](img/attention-word.png)

*What to notice: the staircase. The head spells the word while it is sung: те, фл, э, шки, всё. Nobody taught it timing directly. It reads the 17 % of guide in the state and the hints, and finds the matching letters.*

### Most heads do not read

The generator has 24 × 16 = 384 such heads. **Seven do nearly all the reading.**

![Attention on the sung word, and on one favourite token, for all 384 heads](img/all-heads.png)

*What to notice: on the left, seven bright cells in layers 2 to 6. On the right, nearly every head has a favourite single token.*

Layer 2 head 4 is a good example. Whatever is sung, 44 % of its attention sits on the stress mark in the first «флэ́шки»:

![A head that follows and a head that stares](img/attention-two-heads.png)

*What to notice: the left head climbs through the lyrics. The faint second line is the first verse returning in the last one: same words, so the head glances at both copies. The right head never moves.*

Softmax must give away 100 % even when a head has nothing to say. So heads park on a token whose content is nearly empty: the vector this one would copy from the stress mark is 0.60 long, against a median of 10.04. Parking is the head's way of
saying nothing. The same happens in the blues (on a full stop) and in English (on a comma).

**Control.** Today: the caption, the lyric spelling and the stress marks. Not tried: raising the score of chosen words in the seven reading heads.

## The way back: how the generator learns

### The loss

Take a finished song $x_{music}$, mix in noise at a random `t`, ask for the velocity, and compare it with the true one:

$$L = \frac1N\sum\,(v_{guess} - (\varepsilon - x_{music}))^2 \qquad N = 1640\cdot64 = 104{,}960$$

We ran one real training example, with our own take as the song. At t = 0.5 the loss was **0.624**. It cannot reach 0: the state is a mix, and no network can tell exactly how much of it is noise.

### Sending the blame back

**Backpropagation** asks of every number in the network: if you grew a little, would the loss rise or fall? The answers are the **gradient**. It is computed from the output to the input, one block at a time, by the chain rule.

```mermaid
flowchart LR
  x["token x"] -->|"forward: W·x"| q["query q"] --> s["scores"] --> w["shares w"] --> o["head output"] --> v["velocity v"] --> L(("loss L"))
  L -.->|"2(v − target)/N"| v
  v -.-> o -.-> w -.->|"w(1 − w)"| s -.->|"k / √128"| q
  q -.->|"δ · xᵀ"| W["gradient of W"]
```

1. **At the output:** $\partial L/\partial v = 2(v - target)/N$. The bigger the miss, the bigger the push.
2. **Through the layers.** Because each block only adds to the token, the push also has a clear road straight back past all 24 layers. Without it the signal would fade.
3. **Through softmax:** $\partial w_i/\partial score_i = w_i(1-w_i)$. For «фл» at 71.9 % this is 0.719 · 0.281 = 0.202. For a head that is 99 % sure it is 0.0099, twenty times less. **A head that is sure of itself hardly learns.**
4. **At a matrix:** for `q = W x`, the gradient is $G = \sum_{tokens} \delta\,x^T$, where δ is the push that arrived at the query. Every one of the 820 tokens adds one such product.

The matrix in our example is the query matrix of layer 3's cross-attention, 2048 × 2048. Its size (the root of the sum of squares) is 107.2. Its gradient's size is 0.0091.

### LoRA: train a small correction, not the matrix

The matrix has 4.2 million numbers. **LoRA** freezes it and learns a thin correction from two small matrices:

$$y = W x + \frac{\alpha}{r}\,B\,(A\,x) \qquad A: r\times2048 \quad B: 2048\times r$$

`r` is the **rank**: how many directions the correction may use. A starts random and B starts at zero, so at first nothing changes.

**By hand.** W = identity, x = (1, 2), so y = (1, 2). We want (2, 2). Rank 1, α = 1, A = (0.5, 0.5), B = (0, 0), loss = half the squared miss = 0.5.

- The push: δ = y − target = (−1, 0). The full gradient: G = δxᵀ = [[−1, −2], [0, 0]].
- The gradient of B: G·Aᵀ = (−1.5, 0). Of A: Bᵀ·G = 0, because B is still zero.
- A step of 0.4: B = (0.6, 0). The correction B·A = [[0.3, 0.3], [0, 0]].
- New y = (1 + 0.3·1 + 0.3·2, 2) = (1.9, 2). The loss fell from 0.5 to 0.005.

**For real**, rank 8, α = 16, on the matrix above. The same rules hold: A's gradient came out as exactly 0, and B's matched (α/r)·G·Aᵀ to 0.2 %. Then we took steps of different sizes along B's gradient:

| Size of the correction, % of W | Loss change promised by the gradient | Loss change measured |
|---|---|---|
| 0.56 % | −0.00029 | −0.00022 |
| 5.6 % | −0.0029 | −0.0028 |
| 56 % | −0.029 | **+0.458** |

![The gradient is concentrated, and too big a step breaks the model](img/gradient.png)

*What to notice, left: one direction holds 66 % of the gradient, 8 hold 84 %, 64 hold 97 %. That is why a thin correction can be enough. Right: the gradient is honest for small steps and wrong for big ones. That is why the learning rate matters.*

This is one example and one step. Real training repeats it thousands of times over many songs, and the gradient of a varied set will need more directions.

**Size for our generator.** The released trainer puts LoRA on all four matrices (query, key, value, output) of both attentions in all 24 layers. That is 688,128 numbers per unit of rank:

| Where | rank 8 | rank 64 | share of the generator, rank 64 |
|---|---|---|---|
| all 24 layers, both attentions | 5.5 M | 44.0 M | 2.8 % |
| cross-attention, layers 2–6 only | 0.6 M | 4.6 M | 0.3 % |

**The half-strength trap.** The file stores A and B, and α separately. Trained at rank 64 with α = 128, the correction must be doubled when loaded. If the file lost its α, the loader uses 1, and the LoRA works at half strength.

**What a LoRA could change here, and what it could not** (inferred, not tested): it can shift the voice, the style, and how strongly words are read. It cannot add notes or timing the generator is not given: those come from the guide.

### How ACE itself was trained

From the authors' report (arXiv 2602.00744), in order:

1. **Flow matching**, the loss above, on 20 million songs, then on tasks such as covers, then on 2 million selected songs.
2. **Distillation**, 50 steps down to 8. The fast student is trained by comparing two models: one knows what real songs look like, the other what the student's songs look like. The difference says which way to move
   (*distribution matching*). A critic that tries to tell real from generated sharpens the sound.
3. **Rewards**, for a separate version of the model: clean lyric attention, the staircase you saw above, earns a reward.

**What this means for us.** The released LoRA trainer uses only the first loss. Our model has been through the second. So a LoRA trained the released way may pull it back a little towards the slower, unsharpened model. That is an inference; listen for dullness when we try one.

### Where the gradient cannot go

It flows from the latent back to any matrix here. It does not flow through our score rules, the piano sampler, the code rounding (which needs a trick, see the codes chapter), or "did the recogniser hear the word". For those we can only try
several takes and keep the best, which is what our eight seeds do, or reward the model for good takes.

## What we could improve

| Idea | Basis | Next step |
|---|---|---|
| Seed or switch off the encoder's jitter, so a seed always gives the same take | measured | small change in our node |
| Watch the seven reading heads to catch a lost word without a recogniser | inferred | check against words we know were lost |
| Drop bad takes after the first step | inferred: the guess is already 0.935 like the end | needs the alarm above |
| Push a chosen word («Умка») harder in the seven heads | guess | one small experiment |
| A words-only LoRA in layers 2–6 | inferred | needs training pairs; one song's step takes 9.8 GB |

More detail and the mistakes we made on the way: `findings.md`.

## Sources

- Model code: ComfyUI `comfy/ldm/ace/ace_step15.py`. Loss and trainer: ACE-Step-1.5 `acestep/training_v2/fixed_lora_module.py`, `timestep_sampling.py`.
- ACE-Step 1.5 report 2602.00744; flow matching 2210.02747; rectified flow 2209.03003; DMD2 2405.14867; LoRA 2106.09685. Saved in `docs/research/sources/2026-12-24-number-guide/`.
- Every quoted number: `exp_output/number_guide/chiA_s6/quoted.json`, checked by `scripts/number_guide/check_generator.py`.
