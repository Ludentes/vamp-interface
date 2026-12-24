# Codes: the guide in 16 bits

The generator gets the guide twice: a little of its latent in the start, and the **codes**. A code squeezes 200 ms of sound into one of 64,000 values. It keeps roughly *what* is played and drops *how* it sounds.

**Where the numbers come from.** Code 21 of our guide, 4.20 to 4.40 s, the vowel of «флеш», followed step by step.

**How sure we are.** Measured, unless marked. This chapter also holds a mistake we found in ComfyUI.

## Words you need

- **Quantize:** round to a fixed set of values.
- **Digit, slot:** a code has six slots. Slots 0, 1, 2 hold a digit from 0 to 7, slots 3, 4, 5 from 0 to 4.
- **Hints:** the codes turned back into 64 channels, 25 frames a second.
- **tanh:** a soft squash. Every number ends between −1 and 1.
- **Planner:** ACE's own language model, which can write codes from a text. In covers it is off.

## You are here

```mermaid
flowchart LR
  S["Written notes"] --> G["Guide singer"] --> M["Mix"] --> E["Sound to latent"] -->|"1640×64"| C[["CODES"]] -->|"hints 1640×64"| D["Generator"]
  E -->|"1640×64"| D --> A["Latent to sound"] --> J["Judges"]
  W["Words and caption"] --> D
  style C fill:#ffd54f,stroke:#333,stroke-width:3px
```

```mermaid
flowchart LR
  F["5 frames<br/>5×64"] --> P["read and sum up<br/>1×2048"] --> Z["6 numbers"] --> R{{"round"}} --> I["6 digits = 1 code"] --> U["1×2048"] --> H["5 hint frames<br/>5×64"]
```

1640 frames / 5 = 328 codes for the song. Each step looks only at its own 200 ms. When we changed one digit of code 21, the hints outside its five frames did not move at all.

## From five frames to six numbers

A small attention network (105 million numbers, two layers) reads the five frames. A sixth, learned token sits in front and collects a summary. That summary has 2048 numbers and is multiplied by a 6 × 2048 matrix:

**(4.531, 0.155, −0.367, 0.271, −1.016, 0.953)**

*In an LLM:* the same idea as the [CLS] token of BERT: an extra token whose job is to hold the summary.

## Rounding: this is where knowledge is thrown away

This method is called **FSQ**, finite scalar quantization. Each of the six numbers is rounded alone.

**By hand**, for a slot with 5 levels and the number 0.3:

1. Move from −1…1 to 0…4: (0.3 + 1) / 2 · 4 = 2.6.
2. Round: 3. That is the digit.
3. Back: 3 / 4 · 2 − 1 = 0.5. So 0.3 became 0.5.

**For real.** First a soft squash, s · tanh(x / s), with s = 1.143 for 8 levels and 1.25 for 5. Then a limit to −1…1, then the three steps above:

| Slot | raw | squashed | limited | on the scale | digit | value |
|---|---|---|---|---|---|---|
| 0 | 4.531 | 1.142 | 1.000 | 7.00 of 7 | **7** | 1.000 |
| 1 | 0.155 | 0.154 | 0.154 | 4.04 of 7 | **4** | 0.143 |
| 2 | −0.367 | −0.355 | −0.355 | 2.26 of 7 | **2** | −0.429 |
| 3 | 0.271 | 0.267 | 0.267 | 2.53 of 4 | **3** | 0.500 |
| 4 | −1.016 | −0.839 | −0.839 | 0.32 of 4 | **0** | −1.000 |
| 5 | 0.953 | 0.803 | 0.803 | 3.61 of 4 | **4** | 1.000 |

Six digits make one number, like digits of a price, only with other bases:

7·1 + 4·8 + 2·64 + 3·512 + 0·2560 + 4·12,800 = **52,903**

There are 8·8·8·5·5·5 = 64,000 codes. That is 16 bits per 200 ms, or 80 bits per second. An MP3 at 320k has 4000 times more.

*In an LLM:* a code is exactly a token from a vocabulary of 64,000. That is the reason for codes: ACE's planner is a language model, and language models write tokens.

## The mistake we found

The table shows what ACE's *authors* do. **ComfyUI, the program we use, does something else.** In place of the limit it squashes a second time. tanh(1.142) = 0.815, so slot 0 lands on 6.35 of 7, and the digit is 6. No number, however large, can reach 7. The digit 0 is out of reach too. In the same way the outer digits of the 5-level slots get rarer.

| Code 21 | digits | number |
|---|---|---|
| authors | 7, 4, 2, 3, 0, 4 | 52,903 |
| ComfyUI | 6, 4, 2, 3, 1, 3 | 42,662 |

![Digits of slot 0: the planner, the authors' rounding, ComfyUI's rounding](img/codes-digits.png)

*What to notice: the planner, trained by the authors, loves 0 and 7 (orange). In our covers they never appear.*

Two tests say the authors' way is the trained one: the planner's habits above, and silence. Silence should give code 35,847, a number ComfyUI itself uses for silence. The authors' rounding gives it in 99.3 % of the frames, ComfyUI's never.

So all our covers were made with slightly wrong codes: only 0.6 % of the codes are equal. The hints still point nearly the same way (cosine 0.91), because most digits miss by one.

**Did the right codes make better covers?** We fixed the rule before looking. Three songs, 8 seeds, only the rounding changed:

| Song | Words | Notes right | Metallic buzz (limit 8) |
|---|---|---|---|
| Russian jazz | 94 → 94 % | 89 → 91 % | 7.3 → 8.8 dB |
| Russian blues | 89 → **85 %** | 87 → **80 %** | 7.8 → 9.6 dB |
| English jazz | 91 → 89 % | 88 → 91 % | 7.0 → 8.9 dB |

No. The blues got worse, so by our rule nothing changes until Kirill has listened (`listen_2026-12-24_rounding/`). We do not know why the right codes do not help. All our other settings were chosen with the wrong ones. Details: `docs/research/2026-12-24-comfyui-code-rounding.md`.

## What does a code know?

From an earlier probe with 31 clips and test scales, made with ComfyUI's rounding:

- **Slots 0 and 2 carry the note.** From these two digits alone the note can be guessed right in 48 % of the cases; from the other four in 18 %; blind guessing gives 14 %.
- **But not the octave.** The digits repeat after 6 or 12 semitones. So the codes say "G", not "which G". ACE then picks the range it likes. That is why low notes jumped up before we gave ACE a bit of the guide's latent in the start.
- **The rest is texture:** words, attack, band.
- The exact code almost never repeats. In our 328 codes, 291 are different.

## Back to 64 channels

The six values are multiplied by a 2048 × 6 matrix, copied five times, marked "frame 1…5", and a second small network (105 million numbers) writes five frames. For frame 105 the first numbers are −0.175, 1.992, 0.855, …

**The hints are not a copy of the latent.** Their likeness to the guide's own latent is only 0.21. They are a language of their own, and the generator learned to read it.

How much does a digit matter? We moved each digit of code 21 by one:

| Slot | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| Hints still alike | 0.935 | 0.985 | 0.992 | 0.974 | 0.973 | 0.973 |

Slot 0 weighs most here, one of the two that carry the note.

## Turn the knob

**Cover strength** says for how many steps ACE may see the hints ([`cover_strength`](parameters.md#cover-strength)). At 1.0 always. At 0.5 the words fell apart in an early test. We keep 1.0.

## The way back

Rounding is a staircase: flat, then a jump. Its slope is 0 almost everywhere, so no gradient comes through. The trick is the **straight-through estimator**: on the way back, pretend the rounding was not there. The [learning chapter](learning.md) shows it with the numbers of code 21, including a digit that *cannot* learn.

## What we could improve

| Idea | Why | Effort | Status |
|---|---|---|---|
| Rounding as a switch per song | jazz and blues react differently | small | waits for Kirill's ear ([`code_rounding`](parameters.md#rounding-of-the-guides-codes)) |
| Repeat the pitch-digit probe with the right rounding | our picture of the slots comes from the wrong one | small | open |
| Write the note digits ourselves | no synthetic voice in the codes | large | studied; the octave stays unsolved |
| Tell ComfyUI's makers | everybody's covers are affected | small, but public | needs Kirill's word |

Next: [words and caption](words.md).
