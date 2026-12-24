# Sound to latent and back: 60 times smaller

ACE does not work on sound directly. An **encoder** turns every 40 ms of sound into 64 numbers, a **decoder** turns them back. Together they are called an **autoencoder**, here a **VAE**. We use the encoder once, for the guide, and the decoder once, for the finished song.

**Where the numbers come from.** The guide of the take `chiA_s6` and its final latent, pushed through both networks again.

**How sure we are.** Measured, unless marked *(source)* or *(inferred)*.

## Words you need

- **Latent:** the compressed form. 64 **channels** (rows), 25 **frames** a second (columns).
- **Convolution:** a small filter slides over the sound. Each output number is a weighted sum of a few neighbours.
- **Stride:** how far the filter jumps. Stride 2 leaves half as many frames.
- **Nonlinearity:** a bent function between two filters. Without it, many filters would be no stronger than one.

## You are here

```mermaid
flowchart LR
  S["Written notes"] --> G["Guide singer"] --> M["Mix"] -->|"2×3,148,800"| E[["SOUND TO LATENT"]] -->|"64×1640"| C["Codes"] --> D["Generator"]
  E -->|"64×1640"| D -->|"64×1640"| A[["LATENT TO SOUND"]] -->|"2×3,148,800"| J["Judges"]
  W["Words and caption"] --> D
  style E fill:#ffd54f,stroke:#333,stroke-width:3px
  style A fill:#ffd54f,stroke:#333,stroke-width:3px
```

One second of stereo sound is 96,000 numbers. One second of latent is 25 · 64 = 1600. That is 60 times less.

## Shrinking step by step

```mermaid
flowchart LR
  X["sound<br/>2×3,148,800"] --> a["128×3,148,800"] -->|"÷2"| b["128×1,574,400"] -->|"÷4"| c["256×393,600"] -->|"÷4"| d["512×98,400"] -->|"÷6"| e["1024×16,400"] -->|"÷10"| f["2048×1640"] --> g["128×1640"] --> h["64 middles + 64 widths"]
```

2 · 4 · 4 · 6 · 10 = 1920 samples become one frame. At 48,000 samples a second that is 40 ms.

The picture gets shorter in time and richer in channels. The first layers see single vibrations; the last ones can see syllables. The encoder has 84.3 million numbers, the decoder 84.4 million and the same shape backwards.

### The first filter, by hand

*Toy:* filter (1, −1), sound 3, 5, 5, 2. Output: 3−5, 5−5, 5−2 = −2, 0, 3. This filter hears change and ignores steady sound.

*For real:* channel 0 of the first layer, at 4.32 s. The filter covers 7 samples. Our guide is mono, so left and right are equal.

```text
sound           -0.1218 -0.1352 -0.1511 -0.1489 -0.1203 -0.0754 -0.0302
weights, left    0.1168  0.1890 -0.0635  0.2178 -0.0790  0.0750 -0.1269
weights, right   0.1082  0.2279 -0.1731  0.2611 -0.0098  0.1976 -0.0044
```

Multiply sample by weight and add all 14 products: −0.1252. Add the bias −0.2227: **−0.3479**. The network has 127 more such filters in this layer alone.

### The bend: snake

$$snake(x) = x + \frac1\beta\sin^2(\alpha x)$$

A straight line with a wave on it. Its inventors showed that networks with ordinary bends fail to continue a periodic pattern, and this one succeeds *(source)*. Sound is periodic, so it fits.

For our number, with the learned α = 1.0235 and β = 0.9921: sin(1.0235 · −0.3479)² = 0.1215. So −0.3479 + 0.1215 / 0.9921 = **−0.2254**.

## The latent of our word

Frame 108 starts at 108 / 25 = 4.32 s. Its first six numbers:

(0.0913, −0.0087, 1.3616, 0.3404, 0.6785, −1.8671, …)

They have no names. No channel is "pitch" or "loudness".

**Middle and width.** A VAE does not give one value but a small cloud: a middle and a width. In training, a random point from the cloud is used, so that near points must sound alike. Here the widths are about 0.0003, and the middles are around 1. So the cloud is practically a point: a random choice changes nothing. ACE's authors say why: for the last
100,000 training steps they removed the loss that keeps the cloud wide *(source)*.

*In an LLM:* the tokenizer turns text into pieces and back **without any loss**. This one is learned and loses something. Tokens are whole numbers from a list; a latent is 64 free numbers.

## What does one frame control?

We erased frame 108 of the finished song (set it to zero) and decoded again.

![Reach of one frame, and the effect of each channel](img/latent-reach.png)

*What to notice, left: the change is largest inside the frame, but it spreads. 90 % of its energy lies between 4.30 and 4.40 s; traces reach from 4.03 to 4.67 s. Right: no channel owns the word. Erasing the strongest, 29, changes the sound seven times more than erasing the weakest.*

So neighbouring frames share the work. If you want to replace a stretch of a song, cut at least 0.1 s away from what you want to keep, better in a pause.

## How good is the copy?

We encoded the guide and decoded it again. Sample by sample the copy looks bad: the error is only 6.7 dB below the signal. The ear hardly notices, because the decoder does not try to copy the wave. It writes a new wave with nearly the same spectrum: a typical cell differs by 3.4 dB.

This matters for measurements: **never compare two songs sample by sample after a VAE.** Compare latents, spectra or pitch.

## Turn the knob

| Setting | Test | Result |
|---|---|---|
| ComfyUI's encoder jitter | Russian jazz, 8 seeds | ComfyUI adds random changes to the network's inner numbers, so the same seed gave another take. Now off: [`encoder_jitter`](parameters.md#encoder-jitter) |
| Middle or random point | same guide encoded twice | 99.5-100 % of the codes are the same, so it does not matter: [`vae_mean_sampling`](parameters.md#sample_latent-switch) |

The decoder has no knobs that change the sound. What you hear in the final file is what the generator wrote, seen through a fixed window.

## How it learned

Three forces *(source: Stable Audio Open, which uses the same type of network; ACE's report confirms the judge and the cloud)*:

1. The spectra of input and output must match, measured with several window sizes.
2. A **judge network** (discriminator) tries to tell copies from recordings, and the autoencoder learns to fool it. This brings back crisp detail, which a spectrum loss alone would blur.
3. The cloud must not be too thin or too far from zero. Very small weight.

The generator was trained later, on finished latents. So **the generator never heard a sound**. Its loss only compares latents. The [learning chapter](learning.md) sends a real gradient through the decoder and shows that it could be otherwise.

## What we could improve

| Idea | Why | Effort | Status |
|---|---|---|---|
| Check the guide after encoding and decoding: are the words still clear? | what the encoder loses, ACE never sees | small: we have the recogniser | idea |
| Cut and join takes in the latent, in pauses | one good line from another seed | medium | idea; reach measured above |

Next: [codes](codes.md).
