# Sound to latent and back: 60 times smaller

ACE does not work on sound directly. An **encoder** turns every 40 ms of sound into 64 numbers, a **decoder** turns them back. Together they are called an **autoencoder**, here a **VAE**. We use the encoder once, for the guide, and the decoder once, for the finished song.

**Where the numbers come from.** The guide of the take `chiA_s6` and its final latent, pushed through both networks again.

**How sure we are.** Measured, unless marked *(source)* or *(inferred)*.

## Words you need

- **Latent:** the compressed form. 25 **frames** a second (rows), 64 **channels** (columns).
- **Convolution:** a small filter slides over the sound. Each output number is a weighted sum of a few neighbours.
- **Stride:** how far the filter jumps. Stride 2 leaves half as many frames. *By hand:* sound 3, 5, 5, 2, 4, 4, filter (1, 1), stride 2 → 8, 7, 8.
- **Nonlinearity:** a bent function between two filters. Without it, many filters would be no stronger than one.

## You are here

```mermaid
flowchart LR
  S["Written notes"] --> G["Guide singer"] --> M["Mix"] -->|"3,148,800×2"| E[["SOUND TO LATENT"]] -->|"1640×64"| C["Codes"] -->|"hints"| D["Generator"]
  E -->|"1640×64"| D -->|"1640×64"| A[["LATENT TO SOUND"]] -->|"3,148,800×2"| J["Judges"]
  W["Words and caption"] --> D
  style E fill:#ffd54f,stroke:#333,stroke-width:3px
  style A fill:#ffd54f,stroke:#333,stroke-width:3px
```

| | Shape | Clock |
|---|---|---|
| **In** | sound: 3,148,800 samples × 2 | 48,000 samples a second |
| **Out** | latent: 1640 frames × 64 | one frame = 40 ms |

**18 ms get lost here.** The guide has 3,150,545 samples, and that is not a whole number of frames: 1745 are left over. ComfyUI cuts the rest from *both* ends, so 872 samples, 18 ms, are gone from the start. The whole cover runs that much ahead of our score. We found this while writing: two chapters showed different numbers for the same frame. Guides built since then have full length ([findings](findings.md)). The times below are on the clock of the cover.

One second of stereo sound is 96,000 numbers. One second of latent is 25 · 64 = 1600. That is 60 times less.

## Shrinking step by step

```mermaid
flowchart LR
  X["sound<br/>3,148,800×2"] --> a["3,148,800×128"] -->|"÷2"| b["1,574,400×128"] -->|"÷4"| c["393,600×256"] -->|"÷4"| d["98,400×512"] -->|"÷6"| e["16,400×1024"] -->|"÷10"| f["1640×2048"] --> g["1640×128"] --> h["64 middles + 64 widths"]
```

2 · 4 · 4 · 6 · 10 = 1920 samples become one frame. At 48,000 samples a second that is 40 ms.

The picture gets shorter in time and richer in channels. The first layers see single vibrations; the last ones can see syllables. The encoder has 84.3 million numbers, the decoder 84.4 million and the same shape backwards.

### The first filter, by hand

*Toy:* filter (1, −1), sound 3, 5, 5, 2. Output: 3−5, 5−5, 5−2 = −2, 0, 3. This filter hears change and ignores steady sound.

*For real:* channel 0 of the first layer, at 4.32 s. The filter covers 7 samples. Our guide is mono, so left and right are equal.

```text
sound            0.0807  0.1187  0.1549  0.1725  0.1642  0.1402  0.1263
weights, left    0.1168  0.1890 -0.0635  0.2178 -0.0790  0.0750 -0.1269
weights, right   0.1082  0.2279 -0.1731  0.2611 -0.0098  0.1976 -0.0044
```

Multiply sample by weight and add all 14 products, 7 left and 7 right: 0.1207. Add the bias −0.2227: **−0.1020**. The network has 127 more such filters in this layer alone.

### The bend: snake

$$snake(x) = x + \frac1\beta\sin^2(\alpha x)$$

A straight line with a wave on it. Its inventors showed that networks with ordinary bends fail to continue a periodic pattern, and this one succeeds *(source)*. Sound is periodic, so it fits. (This version has a second learned number, β; it comes from a later sound network, BigVGAN *(source)*.)

For our number, with the learned α = 1.0235 and β = 0.9921: sin(1.0235 · −0.1020)² = 0.01086. So −0.1020 + 0.01086 / 0.9921 = **−0.0911**.

## The latent of our word

Frame 108 starts at 108 / 25 = 4.32 s. Its first six numbers in the guide:

(−0.717, 0.625, 2.004, −0.488, 0.165, −1.541, …)

The [generator chapter](generator.md) starts from the first of them. They have no names. No channel is "pitch" or "loudness".

**Middle and width.** A VAE does not give one value but a small cloud: a middle and a width. In training, a random point from the cloud is used, so that near points must sound alike. Here the widths are about 0.0003, and the middles have a typical size of 1. So the cloud is practically a point: a random choice moves the latent by about 0.03 %. A likely reason *(inferred)*: for the last 100,000 training steps ACE's authors removed the loss that keeps the cloud wide, to get a sharper sound *(source)*.

*In an LLM:* the tokenizer turns text into pieces and back **without any loss**. This one is learned and loses something. Tokens are whole numbers from a list; a latent is 64 free numbers.

## What does one frame control?

We erased frame 108 of the finished song (set it to zero) and decoded again.

![Reach of one frame, and the effect of each channel](img/latent-reach.png)

*Orange: the four strongest channels. What to notice, left: the change is largest inside the frame, but it spreads. 90 % of its energy lies between 4.30 and 4.40 s; traces reach from 4.03 to 4.67 s. Right: no channel owns the word. Erasing the strongest, 29, changes the sound seven times more than erasing the weakest.*

So neighbouring frames share the work. If you want to replace a stretch of a song, cut at least 0.1 s away from what you want to keep, better in a pause.

## How good is the copy?

We encoded the guide and decoded it again. Sample by sample the copy looks bad: the error is only 6.7 dB below the signal. But the copy is uneven:

| Range | Error below the signal |
|---|---|
| 300-1000 Hz | 18.2 dB: follows the wave closely |
| 1-4 kHz | 7.7 dB |
| 4-8 kHz | −2.2 dB: the error is *louder* than the signal |
| 8-16 kHz | −1.7 dB |

Up there the decoder does not copy the wave. It writes a new one with a similar spectrum. Our loud cymbal sits there, so it spoils the total. In the spectrum a typical louder cell (within 50 dB of the loudest) differs by 3.5 dB.

This matters for measurements: **never compare two songs sample by sample after a VAE.** Compare latents, spectra or pitch.

## Turn the knob

| Setting | Test | Result |
|---|---|---|
| Middle or random point of the cloud ([`encoder_jitter`](parameters.md#encoder-jitter)) | Russian jazz, 8 seeds | ComfyUI takes a random point, and no seed controls it. 99.5-100 % of the codes stay the same, but the generator passes the tiny difference on: the same seed then gives a slightly different take (finished latents 0.98-0.995 alike, words found move by about 0.01, at most 0.03). Now off, so a take can be repeated |

The decoder has no knobs that change the sound. What you hear in the final file is what the generator wrote, seen through a fixed window.

## How it learned

Three forces *(source: Stable Audio Open, which uses the same type of network. ACE's report confirms the second and the third, says the third was switched off at the end, and does not list its spectrum losses)*:

1. The spectra of input and output must match, measured with several window sizes.
2. A second network, the **discriminator**, tries to tell copies from recordings, and the autoencoder learns to fool it. This brings back crisp detail, which a spectrum loss alone would blur.
3. The cloud must not be too thin or too far from zero. Very small weight.

The generator was trained later, on finished latents. So **the generator never heard a sound**. All its lessons live in the latent or inside the network: the flow loss, and later a discriminator that also looks at latents *(source)*. The [learning chapter](learning.md) sends a real gradient through the decoder and shows that it could be otherwise.

## What we could improve

| Idea | Why | Effort | Status |
|---|---|---|---|
| Check the guide after encoding and decoding: are pitch and note starts still clear? | what the encoder loses, ACE never sees | small | idea. Not for the words: those come from the lyrics |
| Cut and join takes in the latent, in pauses | one good line from another seed | medium | idea; reach measured above |

## Sources

- ACE-Step 1.5, its autoencoder: arXiv 2602.00744, section 3.1. Stable Audio Open, the three losses: arXiv 2407.14358, section 4.1.
- VAE: arXiv 1312.6114. Snake: arXiv 2006.08195; with β: BigVGAN, arXiv 2206.04658, and Stable Audio, arXiv 2404.10301.
- The cut at the start: `ComfyUI/comfy/sd.py`, `vae_encode_crop_pixels`; `exp_output/number_guide/chiA_s6/guide_shift.json`.

Next: [codes](codes.md).
