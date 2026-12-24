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
  N["notes and phonemes"] --> D1["length of each phoneme<br/>3.8 M numbers"] --> P["pitch line<br/>5.9 M"] --> V["tension and breath<br/>11.8 M"] --> A["acoustic network<br/>51.1 M"] -->|"mel 314×128"| H["vocoder<br/>14.2 M"] -->|"160,768 samples"| W["voice"]
```

The first three each have a reader of their own in front, which turns phonemes into vectors: 13.6 M more each. (The acoustic network has one inside.) Together 128 M.

| | Shape | Clock |
|---|---|---|
| **In** | 122 notes with syllables | seconds |
| **Out** | one voice, 44,100 samples a second | same start times; the phrase below begins at 1.75 s |

The phrase «бросьте пульты, бросьте флешки» is 314 frames: 314 · 512 = 160,768 samples, 3.65 seconds.

## How long is each sound?

The score says when the *vowel* starts. The first network decides how much time the consonants need. They are taken from the time before the vowel.

| Phoneme | f | l | e | sh | kj | E |
|---|---|---|---|---|---|---|
| Frames | 7 | 4 | 41 | 12 | 9 | 40 |
| Length, about | 81 ms | 46 ms | 476 ms | 139 ms | 104 ms | 464 ms |

Together 113 frames = 57,856 samples = 1.31 s.

So «ф» begins at 3.98 s, and the vowel comes on time, at 4.11 s. 7 + 4 = 11 frames, about 130 ms, of preparation. Singers do the same.

## How high, exactly?

Real singers do not jump from note to note. The sung pitch is a sum:

$$pitch = note + glide + deviation + vibrato$$

**Glide** is the short slide from one note to the next, 80 ms. At 4.35 s, in the middle of the vowel: 67 + 0 + 0.044 − 0.013 = **67.031**, or 392.7 Hz.

- **Deviation** comes from the pitch network. It is worth a look: at 4.2 s it dips about one semitone under the note and then climbs. Singers call this a **scoop**. Nobody wrote it in the score.
- We ask the network for 60 % expressiveness (setting [`pexp`](parameters.md#pitch-expression-pexp)). This is an *input* of the network, not a volume knob on its answer: 0 % stays close to the written notes, 100 % sings fully in the singer's own style. At the full setting only 89 % of the notes lie within 15 cents of the score; at our setting all of them do (one song).
- **Vibrato** is ours: 5.6 Hz, 23 cents to each side, in the last 70 % of the note. The late start is our choice.

![Pitch and mel picture of the word](img/singer-word.png)

*What to notice, top: the scoop at 4.2 s, then the slide down into «ки». Bottom: bright stripes are the harmonics of a vowel. They bend with the pitch. «sh» has no stripes: it is noise.*

## From numbers to a picture of sound

Every frame gets a **condition**: a list of 384 numbers. It is a sum of simple parts: which phoneme, how high, how tense, how breathy, whose voice.

**The pitch part, for real.** The network takes x = ln(1 + 392.7 / 700) = 0.4453 and calculates for each of the 384 places: weight · x + bias. (Bias: a fixed learned number added at the end.) For the first place:

−0.1199 · 0.4453 + 0.0098 = **−0.0436**

The first four numbers of the pitch part are (−0.0436, 0.0192, 0.0561, −0.0039). One pitch, spread over 384 directions.

**The voice part** is a fixed list of 384 numbers for CHiAKi: (0.0069, 0.0228, 0.0000, 0.0379, …). Another list, another singer, same network.

*In an LLM:* the same trick as token embedding plus position embedding: different facts are added into one vector, and the network learns to read them apart.

### Two passes: rough, then fine

A quick network draws a rough mel. Then a flow network, like ACE's generator, adds detail: it mixes the rough picture with noise and walks back in 20 steps. It starts at 30 % noise, not 100 %. DiffSinger's authors call this **shallow diffusion** *(source)*: a simple network alone gives a blurry picture, and starting part of the way saves time.

*By hand,* 30 % noise means 0.3 · noise + 0.7 · rough. A cell with rough value −2.0 and noise 0.5: 0.3 · 0.5 + 0.7 · (−2.0) = −1.25.

We rendered the phrase again and compared mels. The number is the typical difference per cell, in log units:

| Compared with the version in our guide | Difference |
|---|---|
| rough picture only | 0.42 |
| 1 step | 0.51 |
| 20 steps, as in our guide, new noise | 0.57 |
| *for comparison:* two such new renders with each other, two renders of ours | 0.57 |

The surprise is in the last line. **Two renders with the same settings differ as much as the largest change in this table.** Only the noise is new. (Pitch and tension were held fixed here; a full rebuild differs more.) The rough picture is *closer* to our version than a full second render, because it has no random detail. "Closer" is not "better": blurry is always near the middle.

*In practice:* save the guide's audio. OpenUtau, the program that runs the singer, returns its stored sound if nothing in a phrase changed. But build the song again from the score, clear the store or change computers, and the networks draw new noise.

## From picture to sound

The vocoder gets the mel **and** the pitch. It builds a wave with that pitch and shapes it with small filters, in one pass. Training has set the filters so that the result fits the mel. Each frame of 128 numbers becomes 512 samples. The samples at 4.35 s start 0.249, 0.246, 0.237, 0.221, 0.207, …

As a check we fed the stored mel and our rebuilt pitch line into the vocoder. The result correlates 0.82 with the stored sound. It is not 1, probably because the wave's phase follows tiny pitch differences and our rebuilt line is not exact *(inferred)*. The vocoder also draws a little noise of its own: the same input twice gives 0.998.

## Turn the knob: what reaches the cover?

"Words" is the share of our words a recogniser finds, "note starts" the share that is on time; the [judges chapter](judges.md) explains both.

| Setting | Test (8 seeds) | Result |
|---|---|---|
| Singer: Awata → CHiAKi | Russian jazz | words 0.910 → 0.932; note starts 0.80 → 0.70; tune (kappa) 0.42 → 0.34; high harmonics 3.5 → 7.1 dB; taste 3.72 → 4.11 |
| | Russian blues | words 0.869 → 0.900; note starts 0.80 → 0.73; **tune 0.48 → 0.30**; high harmonics 4.9 → 7.7 dB; taste 4.13 → 4.15 |
| | English jazz | words 0.859 → 0.902; note starts 0.77 → 0.72; tune 0.48 → 0.46; high harmonics 4.1 → 7.1 dB; taste 4.00 → 4.16 |
| Softer CHiAKi (less tension *and* more breath) | Russian jazz | high harmonics 7.1 → 6.3 dB |

"High harmonics" is the measure we call buzz; the judges chapter explains why it is not a safe one. So CHiAKi is not better in everything. In the words the differences are small enough to be chance. The note starts are not: CHiAKi's are already looser in the guide (0.83 against Awata's 0.91). The weakest place is the blues: there only 79-86 % of the notes in the covers have a readable pitch (Awata 94-97 %). We use CHiAKi because Kirill likes it, and because songs made with Awata may not be sold.

**The guide's own clarity does not decide the cover's.** The recogniser finds only 67 % of the words in CHiAKi's guide, but 93 % in the covers. With Awata: 90 and 91 %. ACE takes the words from the lyrics; the guide brings notes and time. More: [`guide_singer`](parameters.md#guide-singer), [`tension`](parameters.md#tension).

**A hard l.** Our earlier singer, Awata, sang «флешки» with a soft l. We gave the singer a hard l by hand, and at the same time wrote «флэ́шки» in ACE's lyrics. A soft l shows in the second **resonance** of the vowel's start: the mouth makes a peak near 2,500 Hz. In the covers this peak moved from 2392-2555 Hz (three takes) to 1165-2313 Hz (four takes). So the sound changed, though not equally in every take. We changed two things at once, so we do not know which one did it. CHiAKi gets the same hard l; its covers measure 1479-2258 Hz.

## How the singer learned

Each network has its own loss *(source: DiffSinger's code and its default settings; CHiAKi's own settings for the first three we have not seen)*:

- **lengths:** the squared difference from the recorded lengths;
- **pitch, tension, breath:** the **flow loss** of the [generator chapter](generator.md): walk from noise to the recorded curve. So the pitch line, scoop included, is also a random draw;
- **acoustic network:** the flow loss, plus 0.2 times the error of the rough picture. No vocoder and no ear is in this loss;
- **vocoder:** another network must not be able to tell the result from a recording, and the mel must match (see [learning](learning.md)). It learned from several singers, not only from CHiAKi *(source: its notes)*.

The acoustic network and the vocoder were trained apart. The three small ones may have been trained together; that is not published. We use all of them frozen.

## What we could improve

| Idea | Why | Effort | Status |
|---|---|---|---|
| Fix the noise, so a render can be repeated | the same score should give the same guide | medium: random numbers are drawn inside four of the model files, [`diffsinger_noise`](parameters.md#singers-own-randomness) | idea |
| Do several renders of one guide give different covers at all? | renders differ, but perhaps only in their fine grain | small | open question. Keeping the *clearest* guide makes no sense: its clarity does not predict the cover |
| Tighter note starts for CHiAKi | 0.70 against Awata's 0.80 | small: move starts, check lengths | idea |

## Sources

Text copies are in `docs/research/sources/` (dates in the names).

- DiffSinger, shallow diffusion: arXiv 2105.02446; its code and settings: `2026-12-21-diffsinger-architecture`, `2026-12-20-conditioned-vocal`.
- CHiAKi's vocoder, recipe and data: `2026-12-24-number-guide`, `chiaki-vocoder-notes` and `chiaki-vocoder-training-config`. HiFi-GAN: arXiv 2010.05646.
- CHiAKi's settings: the voicebank's `dsconfig.yaml` and `readme.txt`.
- Our tests: `docs/research/2026-12-23-chiaki-guide-retest.md`; hard l: `docs/research/2026-12-23-long-vowels-and-barks.md`.

Next: [the mix](mix.md).
