# The mix: leave room for the words

ACE hears one recording: voice and band together. If a cymbal covers the voice, ACE loses the words. This chapter is about the arithmetic that prevents it. No network here either.

**Where the numbers come from.** We rebuilt the guide `jazz_ru_v6_chiA` from its parts and compared it with the file: the largest difference is 0.000015.

**How sure we are.** Everything is measured. Where we say *why* it helps, that is *(inferred)*.

## Words you need

- **Sample:** one number of a waveform. 48,000 per second.
- **dB (decibel):** loudness as a ratio. Gain = 10^(dB/20). −6 dB is half, −20 dB is a tenth.
- **STFT:** cut the sound into short windows and measure each one's frequencies. Ours: 1024 samples (21 ms), a new window every 256 samples (5.3 ms), 513 frequencies, 46.9 Hz apart.
- **Cell:** one frequency in one window.
- **Clearance:** how far the voice stands above the band, in dB.

## You are here

```mermaid
flowchart LR
  S["Written notes"] --> G["Guide singer"] -->|"voice"| M[["THE MIX"]] -->|"3,150,545 samples"| E["Sound to latent"] --> C["Codes"] --> D["Generator"] --> A["Latent to sound"] --> J["Judges"]
  S -->|"piano, drums"| M
  W["Words and caption"] --> D
  style M fill:#ffd54f,stroke:#333,stroke-width:3px
```

```mermaid
flowchart LR
  V["voice, peak 0.89"] --> K["carve"]
  B["0.5 · piano + drums"] --> K -->|"quieter band"| C{"clearance<br/>6 dB?"} -->|yes| P["add"] --> N["peak to 0.89"] --> O["guide"]
  V --> C
  C -->|no| X["stop"]
```

| | Shape | Clock |
|---|---|---|
| **In** | voice at 44,100 samples a second; piano and drums as notes | seconds |
| **Out** | 3,150,545 samples, 48,000 a second, one channel copied to left and right | same start times |

First the voice is brought from 44,100 to 48,000 samples a second.

## Adding sounds

Sound adds up, sample by sample. The voice's highest peak is 0.478. We bring it to 0.89: gain 0.89 / 0.478 = 1.861. The piano comes in at half its level, the drums 6 dB under the voice. At the end the sum is scaled to a peak of 0.89 again, here by 0.497.

**By hand.** Voice 0.4, band 0.3 → 0.7. If the next pair is 0.4 and −0.3 → 0.1. The ear can still pull the two apart, because they differ in frequency and time. ACE's encoder gets only the sum.

## The problem, in numbers

During our word, in the range where consonants live (3-8 kHz):

- voice: −29.9 dB
- band: −23.4 dB, so 6.5 dB *louder* than the voice

The cause is the ride cymbal. An earlier jazz of ours had even louder drums there, 16.4 dB over the voice. Its covers kept only 9 % of the words. With the voice alone they kept 82 %.

## Carving

For every cell between 250 and 8000 Hz where the voice sings:

$$gain = \min\left(1,\ \frac{0.316\cdot voice}{band}\right)$$

0.316 is 10^(−10/20): the band must stay 10 dB under the voice. `voice` is not the raw cell. It is the average power over 9 neighbouring frequencies, and then the loudest value within 50 ms on both sides, so that the short edges of consonants count too. "Where the voice sings" is a question of time only: at such a moment the band is cut hard at every frequency where the voice has little. At the end the edges are softened: a cell beside a cut cell is turned down a little too.

**By hand.** Voice 2, band 1. Allowed: 0.316 · 2 = 0.632. Gain 0.632, so the band drops by 4 dB. If the band were 0.5, the gain would be 1: leave it alone.

**For real.** The cymbal hit at 4.373 s, in the cell at 5391 Hz:

| voice (strength, no unit) | band | allowed: 0.316 · voice | gain | band after |
|---|---|---|---|---|
| 0.257 | 16.27 | 0.0812 | 0.0812 / 16.27 = 0.0050 | 0.10 |

A gain of 0.0050 is −46 dB. After the cut a little more than allowed is left (0.10, not 0.08), because neighbouring windows overlap when the sound is put back together.

In the middle of the vowel, at 422 Hz, the voice has 10.25 and the piano 0.044. Allowed: 3.24. Gain 1, nothing happens. **During our word 32 % of the cells are turned down, 27 % by more than 1 dB.** The rest of the band stays.

![The voice, the band, and the band after carving](img/mix-carving.png)

*What to notice: the bright horizontal lines are the cymbal, five steady tones. Inside the dotted lines they fade while the voice sings. The top one, at 8.1 kHz, is just outside and stays.*

After carving, the band at 3-8 kHz is at −43.5 dB, 20 dB lower than before.

## The gate

We cut the song into windows of 200 ms and look at those where the voice is loud enough: 254, 244 and 261 in the three ranges. In three ranges the voice must be at least 6 dB above the band, except in 10 % of the windows.

| Range | Median clearance before | after | Windows under 6 dB before | after |
|---|---|---|---|---|
| 300-3400 Hz | 11.3 dB | 18.5 dB | 14 % | 0.4 % |
| 1.5-4 kHz | 3.5 dB | 18.6 dB | 71 % | 0 % |
| 3-8 kHz | −5.1 dB | 15.0 dB | **100 %** | 0 % |

Without carving this guide would be stopped.

## Turn the knob: what reaches the cover?

That earlier jazz, K = 3, 8 seeds, the same song each time. **Swing** is the ratio of long to short eighth in the whole cover; the guide has 1.39 (that song had another tempo than ours).

| Guide | Words recognised | Swing |
|---|---|---|
| full band | 9 % | 1.45 |
| band simply 12 dB quieter | 64 % | 1.26 |
| carved band | 65 % | 1.15 |
| **carved band, bass removed** | **71 %** | **1.36** |
| voice alone | 82 % | 1.08 |

Clearing the band brings the words back, by carving or simply by turning it down (65 and 64 %). Alone, both cost swing. Without the bass the swing measure comes back, though part of it may be the bass that ACE adds itself. The words did not get worse; 65 against 71 % can be chance. So our jazz guides have no bass. This is a setting for jazz, not a rule: a blues guide without its bass gave covers with 19 to 31 short dropouts, with the bass 0 to 2. The voice alone gives the best words here, but in our new jazz every one of 8 such covers fell silent for a moment in the pauses, against none with the carved band. So we keep the band.
More: [`accompaniment`](parameters.md#band-in-the-guide), [`carve_margin`](parameters.md#carving-depth), [`clearance_gate`](parameters.md#clearance-gate-group).

**The tinny cymbal does little harm.** We worried that ACE copies those five steady tones. The three highest it does not: the 5.4 kHz tone stands 29 dB above its surroundings in the guide and 2 dB in the covers, the same as at a control frequency. At 4.4 kHz something does stand out in the covers (4 to 7 dB, about 0 at the control). That may be a trace of the cymbal or simply music; this test cannot tell. The cymbals you hear are ACE's own *(inferred)*.

## The way back

There is no learning here, but the arithmetic would allow it. In a cell that is not cut, voice and band get the same push. In a cut cell something odd happens: the band after the cut is gain · band = 0.316 · voice, so the band's own loudness cancels out. Making the band louder there changes nothing, and the push goes to the *voice* instead. We tried it: band 10 % louder makes the cut cells 0.7 % louder; voice 10 % louder makes them 9 % louder.

## What we could improve

| Idea | Why | Effort | Status |
|---|---|---|---|
| Try margins of 6 and 14 dB | 10 dB was set once and never varied | small | never tried |
| Stereo piano in the guide | the guide is mono; perhaps the covers would be wider | small | never tried ([`guide_mono`](parameters.md#guide-is-mono)) |
| Raise the upper edge from 8 to 10 kHz | the 8.1 kHz tone passes untouched | small | not needed: ACE does not copy it |

## Sources

- No paper: this chapter is arithmetic and our own tests.
- `docs/research/2026-12-22-ace-cover-input-math.md`, `docs/research/2026-12-23-long-vowels-and-barks.md`, `exp_output/number_guide/mix/cymbal.json`.

Next: [sound to latent](latent.md).
