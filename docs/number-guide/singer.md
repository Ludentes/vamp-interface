# The guide singer: from notes to a voice

The score is silent. A synthetic singer, **CHiAKi**, sings it, so that ACE has something to follow. CHiAKi is not one network but a chain of five.

**Where the numbers come from.** The real render of the first phrase, taken from the program's own store (OpenUtau). It matches the recording we used (correlation 0.997).

**How sure we are.** Numbers are measured. *(source)*: from the authors of the software. *(inferred)*: our conclusion.

## Words you need

- **Phoneme:** one speech sound. «флешки» has six: f, l, e, sh, kj, E. "kj" is a soft k; "E" is the voice's name for the last vowel.
- **Frame:** a short slice of time. Here 512 samples of 44,100 per second, so 11.61 ms.
- **Mel spectrogram** ("mel"): a picture of sound. 128 bands from low to high, one column per frame; each number is the loudness of one band as a natural logarithm.
- **Vocoder:** a network that turns a mel into a waveform.
- **Vibrato:** the small regular wobble of a sung pitch. **Cent:** 1/100 of a semitone.

## You are here

```mermaid
flowchart LR
  S["Written notes"] -->|"122 notes"| G[["THE GUIDE SINGER"]] -->|"one voice, 44.1 kHz"| M["Mix"] --> E["Sound to latent"] --> C["Codes"] --> D["Generator"] --> A["Latent to sound"] --> J["Judges"]
  W["Words and caption"] --> D
  style G fill:#ffd54f,stroke:#333,stroke-width:3px
```

```mermaid
flowchart TB
  N["notes and phonemes"] --> D1["1. length of each phoneme<br/>3.8 M numbers"] --> P["2. pitch line<br/>5.9 M"] --> V["3. tension and breath<br/>11.8 M"] --> A["4. acoustic network<br/>51.2 M"] -->|"mel 314×128"| H["5. vocoder<br/>14.2 M"] -->|"160,768 samples"| W["voice"]
```

The first four each have a small reader of their own in front, which turns phonemes into vectors (13.6 M each for the first three). The phrase «бросьте пульты, бросьте флешки» is 314 frames: 314 · 512 = 160,768 samples, 3.65 seconds.

## How long is each sound?

The score says when the *vowel* starts. The first network decides how much time the consonants need. They are taken from the time before the vowel.

| Phoneme | f | l | e | sh | kj | E |
|---|---|---|---|---|---|---|
| Frames | 7 | 4 | 41 | 12 | 9 | 40 |
| Length, about | 81 ms | 46 ms | 476 ms | 139 ms | 104 ms | 464 ms |

So «ф» begins at 3.98 s, and the vowel comes on time, at 4.11 s. 7 + 4 = 11 frames, 128 ms, of preparation. Singers do the same.

## How high, exactly?

Real singers do not jump from note to note. The sung pitch is a sum:

$$pitch = note + glide + deviation + vibrato$$

At 4.34 s, in the middle of the vowel: 67 + 0 + 0.044 − 0.013 = **67.031**, or 392.7 Hz.

- **Deviation** comes from the pitch network. It is worth a look: at 4.2 s it dips about one semitone under the note and then climbs. Singers call this a **scoop**. Nobody wrote it in the score.
- We let 60 % of the network's deviation through (setting [`pexp`](parameters.md#pitch-expression-pexp)). At 100 % the tune line is more human, but fewer notes sit on pitch: 89 % within 15 cents, against 100 %.
- **Vibrato** is ours: 5.6 Hz, 23 cents deep, in the last 70 % of the note, because a wobble from the start sounds nervous.

![Pitch and mel picture of the word](img/singer-word.png)

*What to notice, top: the scoop at 4.2 s, then the slide down into «ки». Bottom: bright stripes are the harmonics of a vowel. They bend with the pitch. «sh» has no stripes: it is noise.*

## From numbers to a picture of sound

Every frame gets a **condition**: a list of 384 numbers. It is a sum of simple parts: which phoneme, how high, how tense, how breathy, whose voice.

**The pitch part, for real.** The network takes x = ln(1 + 392.7 / 700) = 0.4453 and calculates for each of the 384 places: weight · x + bias. For the first place:

−0.1199 · 0.4453 + 0.0098 = **−0.0436**

The first four numbers of the pitch part are (−0.0436, 0.0192, 0.0561, −0.0039). One pitch, spread over 384 directions.

**The voice part** is a fixed list of 384 numbers for CHiAKi: (0.0069, 0.0228, 0.0000, 0.0379, …). Another list, another singer, same network.

*In an LLM:* the same trick as token embedding plus position embedding: different facts are added into one vector, and the network learns to read them apart.

### Two passes: rough, then fine

A quick network draws a rough mel. Then a flow network, like ACE's generator, adds detail: it mixes the rough picture with noise and walks back in 20 steps. It starts at 30 % noise, not 100 %. DiffSinger's authors call this **shallow diffusion** *(source)*: a simple network alone gives a blurry picture, and starting half-way saves time.

We rendered the phrase again and compared mels. The number is the typical difference per cell, in log units:

| Compared with the version in our guide | Difference |
|---|---|
| rough picture only | 0.42 |
| 1 step | 0.51 |
| 20 steps | 0.57 |
| the same settings, only other noise: two renders of ours | 0.57 |

The surprise is in the last line. **Two renders with the same settings differ as much as anything else in this table.** The noise is new each time. The rough picture is *closer* to our version than a full second render, because it has no random detail. "Closer" is not "better": blurry is always near the middle.

*In practice:* save the guide's audio. The same score rendered again gives a slightly different guide, and a guide decides the cover.

## From picture to sound

The vocoder gets the mel **and** the pitch. It builds a wave with that pitch and shapes it with small filters until its mel fits the picture. Each frame of 128 numbers becomes 512 samples. The samples at 4.34 s start 0.249, 0.246, 0.237, 0.221, 0.207, …

As a check we fed the stored mel and our rebuilt pitch line into the vocoder. The result correlates 0.82 with the stored sound. It is not 1 because the wave's phase follows tiny pitch differences, and our rebuilt line is not exact.

## Turn the knob: what reaches the cover?

| Setting | Test (8 seeds) | Result |
|---|---|---|
| Singer: Awata or CHiAKi | Russian jazz | words 0.910 → 0.932; note starts on time 0.80 → 0.70 |
| | English | words 0.859 → 0.902 |
| Softer CHiAKi (less tension) | same songs | metallic buzz 7.1 → 6.3 dB |

So the singer matters, although nobody will hear it. CHiAKi's looser note starts show up in the covers. More: [`guide_singer`](parameters.md#guide-singer), [`tension`](parameters.md#tension).

**One letter mattered too.** CHiAKi sang «флешки» with a soft l. We gave it the phonemes by hand, with a hard l. In the covers the start of the vowel (its second resonance) moved from 2392-2555 Hz to 1165-2313 Hz: ACE copied the new pronunciation.

## How the singer learned

Each network has its own loss, on recordings of a real singer *(source: DiffSinger's code and settings)*:

- **lengths, pitch, tension:** the difference from the recorded singer;
- **acoustic network:** the flow loss from the [generator chapter](generator.md), plus 0.2 times the error of the rough picture. No vocoder and no ear is in this loss;
- **vocoder:** a judge network must not be able to tell the result from a recording, and the mel must match (see [learning](learning.md)).

Training of the next network does not reach back into the one before. We use all five frozen.

## What we could improve

| Idea | Why | Effort | Status |
|---|---|---|---|
| Fix the noise, so a render can be repeated | the same score should give the same guide | medium: a change in OpenUtau, [`diffsinger_noise`](parameters.md#singers-own-randomness) | idea |
| Render 4 guides, keep the clearest | renders differ, and the recogniser is cheap | small | idea |
| Tighter note starts for CHiAKi | 0.70 against Awata's 0.80 | small: move starts, check lengths | idea |

Next: [the mix](mix.md).
