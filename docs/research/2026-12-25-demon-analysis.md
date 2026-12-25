---
status: live
topic: music-generation
---

# DEMON: what is in it for us (2026-12-25)

Kirill: "https://daydreamlive.github.io/DEMON/ is a treasure trove. Let's analyze everything and write down relevant info."

**What was read:** the site and demo pages, the paper, most of the repository's documents, the code of the session, knobs and steering, the example programs and six open work items; frames of two demo videos.
Skimmed or not read: the TensorRT document's details, plugins, the sound-test references, most of the code. **Nothing was run.** Every number below is the authors' unless it says "ours".
Copies: `sources/2026-12-25-demon/`; the paper is in `sources/2026-12-25-live-music/`.

**Decision (Kirill, 2026-12-25): we do not use DEMON. "We want to build something better based on our own research."** It is a yardstick and a source of ideas. We write our own code from the papers and from ACE-Step's own release (check its licence first).
I have read DEMON's code, so ours must not follow its files or structure; note where each idea comes from.

**Correction, same day:** the paper says the source sound is read once, and the first version of this document repeated it. The newer code can write new sound into the running piece
(`write_audio`: replace or add at a given second; the form guide is refreshed too). So **our live score could feed a live ACE-Step**. How fast it is heard is not stated; to be measured in our own build.

**Tried the same evening (one Russian blues, eight seeds, three settings; `exp_output/pipeline_runs/2026-12-25-demon-yardstick/README.md`):** the words survive as well as in our chain, the tune a little less (79 % of notes against 86 %),
and a 101 s song takes 0.7 s instead of 4.0 s with the model kept loaded. So the speed below is real on our card, and Russian singing does not break. No listening yet; live control not tried.
**Corrected by ten recordings of six other songs (`exp_output/pipeline_runs/2026-12-25-demon-many-songs/README.md`):** there DEMON keeps *more* notes than our chain in all six songs (94 % against 86 %), words are level, and the buzz number is worse in all six. The reason is the rounding of the guide's codes, not the program: with the same rounding both keep about 93 % (`exp_output/pipeline_runs/2026-12-25-rounding-many-songs/README.md`).
Our own chain needs 0.9 s a take once ComfyUI may keep the model loaded, with one setting (`exp_output/pipeline_runs/2026-12-25-resident-model/README.md`).

## In short

- DEMON plays **our generator (ACE-Step 1.5 turbo) live**: it keeps making new versions of a 60 s piece while the piece plays, and controls change the next versions.
- **The first gain for us is not the live show but speed.** The model stays loaded and the guide is prepared once.
- **The second is finer control:** more freedom in one part of a song than in another, a blend between two takes, and ready "directions" for brighter, warmer, rougher, sparser.
- It changes **how** music is played, not **what** is played. Exact wishes (this note, this chord, flute now) still belong to our score.
- Unknown and decisive: do Russian words and the tune survive in it? They show no singing test.

## What it is

Diffusion engine by Ryan Fosdick and Daydream, open code. Besides ACE-Step 1.5 turbo (2B) and XL turbo (5B) it runs Stable Audio 3, Magenta RealTime 2 and 3, MiniMax-Music3 and YuE2.
The team's open work items are now mostly about Stable Audio 3, so the ACE-Step side may get less attention.

The trick: several versions are in work at once, each at a different stage of cleaning. One pass moves all of them one step, so a finished version comes out every pass.

| Card | Versions of a 60 s piece per second (8 in work) |
|---|---|
| RTX 5090 | 12.3 |
| RTX 4090 | 8.9 |
| RTX 3090 | 4.2 |

About 12 GB of card memory in use; they ask for a 16 GB card. A pass gets slower with length: 81 ms at 60 s, 381 ms at 240 s.

## Use now: a faster song factory

| | Ours (measured) | Theirs |
|---|---|---|
| Eight 30-50 s takes of one guide | 40.6 s (today, Korobeiniki pop) | about 0.3 s per 60 s cover in their simplest fast mode, so a few seconds for eight |
| Why | the model is loaded again and again (`--cache-none`, our protection against running out of memory), files between steps | model stays loaded; source and text prepared once; only the seed changes |

**First look at our own log (last take of today's run, 48 s song, 4.1 s):** about 2 s pass before the first generation step: opening the model file again, loading the text reader, preparing the guide. The rest is generation, our lyric-coverage check and decoding. One take, read from log times; a proper measurement is still to do.

So part of the gain needs no DEMON: a small program of our own that loads ACE once would do. **First check how much of our 40.6 s is loading.** If most, build that; DEMON's engine only matters after it.

- **DreamVAE**, their small decoder from the model's numbers to sound: Apache 2.0, 37 ms for 60 s. It measures 0.24 dB worse and was judged only by informal listening. Good for quick sketches; finals keep the original decoder.
- **Faster takes change the way of working:** choose from 50 takes instead of 8, or answer a wish in the Workshop while the person waits. Our checks then become the slow part and must be timed too.

## Use soon: finer control

| Their control | What it does | Use for us | To check |
|---|---|---|---|
| `denoise` | how far a version may move from the source | looks like our `--noise-start` | same effect at matching values? |
| `hint_strength` ("structure") | how closely it follows the source's form | looks like our cover strength | same |
| **`sde_denoise_curve`** | the same freedom, but **per moment of the song** | hold the words and tune where they are weak, free the breaks | words and tune checks per section |
| **`x0_target` morph** | glides between two takes made from the same seed | "between A and B" in the Workshop; a smooth change live | does the voice stay clean in the middle? |
| Masked generation | remakes only one part | fix one line, keep the rest | the join |
| Prompt blend | glides from one description to another | genre change inside a song | |
| Timbre and structure reference | takes instrument colour from one recording and form from another | sound like our own best take | only our own recordings |
| `dcw_*` | a correction inside each step, with two strengths; the authors call its audible effect "still being explored" | on our untested list already | blind listening only |
| Channel gains | raises single channels of the model's inner numbers | none yet: the authors do not know what they mean | |

## Directions inside the model ("steering")

A direction is a list of numbers added to the model's inner state at one layer and one step. It pushes the sound one way without changing the text. This is close to what the number guide is hunting for.

- **Ready to try:** 144 vectors for ACE-Step 1.5 turbo are listed openly (`daydreamlive/demon-onnx`, one folder, 3.9 MB): eight qualities, layers 3 to 18, three steps.
  **No licence is stated on that page**, so: experiments only, nothing sold. They are Python pickle files, which can run code when opened: load them only with `weights_only=True`.
- **Only four of eight are trusted by the authors:** brighter (layer 9), warmer (15, sign reversed), rougher (9), sparser (18, applied at 15). Attack, tonality, punch and bass failed their check. Useful strength 5-15 "by ear", it breaks above.
- **TADA** (arXiv 2602.11910) tested the idea on the **older** ACE-Step. Cross-attention layers 7 and 8 of 24 carried instrument, mood, tempo, voice gender and genre. Steering there beat changing the prompt; 32 listeners gave 1279 ratings.
- **It did not carry over to another model.** DEMON's own repeat on Stable Audio 3 lost to plain prompt blending for everything except tempo, with no listening test. Their ACE-Step repeat was prepared but never run.
- **Why it matters to us:** on ACE 1.5 we found that the word-following heads sit in layers 2-6. If style sits higher, style could be pushed while the words stay. This is a guess: other version, other layer numbering to compare.
- **Cheap test:** find the style layers on our ACE 1.5, then push "brighter" in one song at three strengths, with a random direction of the same size as control. Count words and tune, then listen blind.

## For the interactive orchestra

**How fast a control acts** depends on its kind (RTX 5090):

| Kind | Examples | Delay |
|---|---|---|
| Shared by all versions in work | freedom curve, morph | one pass: starts after 14 ms (1 in work), 43 ms (4), 81 ms (8), full effect after several passes |
| Fixed when a version starts | description, source, overall freedom, structure, timbre | 112 ms (1 in work), 471 ms (4), 649 ms (8) |
| Style pack (LoRA) | 16 ready ones: jazz, funk, lo-fi and others | 1.2 s, then none |

These are times inside the engine. Sound buffering comes on top and must be measured here.

**Ways of conducting they already built:**

- **Hands** (camera): one hand's pinch sets the amount of remix, its height the density; the other hand sets timbre and roughness; hands together hold the structure.
- **Face:** mouth opens the remix, smile brightens, brows add grit, head turn warms, a nod holds the structure.
- **Movement in the camera, MIDI knobs, a two-way pad.**
- **An AI agent as conductor:** it moves the controls every two bars through a plan: bring alive, deepen, morph, peak, settle, return.

**Lessons that save us mistakes:**

- Smooth every control. A fast jump gave distortion; their proposed fix lets a full sweep take about a third of a second.
- When the camera loses the hand, keep the last value.
- Show people musical names ("strength"), keep engine names inside.
- One list on the server describes all controls, and screen, MIDI and agent read from it.
- Two or three things per hand, not ten.
- A repeating loop can be heard restarting even with a clean join (their open problem on Stable Audio 3). Our "never stops" plan must listen for this.

**Other live models inside it:**

| Model | Live behaviour | Limit |
|---|---|---|
| Magenta RealTime 3 | plays bass, drums or other parts along with a track, 1.4-1.7 times faster than playing | 13.8 GB |
| MiniMax-Music3 | writes on endlessly from description and words; a new description reaches the ear after about 3.6 s and settles over about 20 s, or 1-4 s if it forgets the past | 28.7 GB, only 1.3 times faster than playing |
| YuE2 | recomposes the song in 21-58 s | not live; non-commercial |

MiniMax is the interesting one: it changes **what** is composed, which DEMON's ACE mode cannot. By DEMON's reading, its licence allows commercial use if "MiniMax-Music3" is shown in the product and yearly revenue stays under US$20M; read the original before relying on it.

## What it cannot do

- Place a note, enforce a chord, guarantee a beat (their own list).
- Run on without end with ACE-Step: the piece has a fixed length and loops. New sound can be written into it while it plays (see the correction above).
- Follow sharp changes exactly: they come out smoothed.
- Serve several people: one session per server.
- Prove it sounds good: the paper has no listening test.
- Show singing: words can be given in code (`encode_text(..., lyrics=…)`), but the live controls have no words field.

## Licence

The code is AGPL-3.0 (some parts MIT). If people use our changed version over a network, we must offer them its source. Fine for experiments. We do not build on it (decision above).
Ideas are free to rebuild ourselves; copying the code is not.

## What to do, in order

1. **Time our own take** in parts: loading, preparing, eight steps, decoding. No download. Decides whether a program that keeps ACE loaded is enough.
2. **DEMON trial** with one of our Russian guides. One question: *do words and tune survive at our settings?* About 40 GB of disk (we have 372 GB free) and 18 GB of downloads.
   Control: the same guide and seeds through our chain. Possible answers: yes; only the tune; neither; could not find out. "Neither" leaves DEMON for instrumental music only.
   In the same trial: time per take, control to sound, memory.
3. **Freedom per moment and morph**, if the trial says yes.
4. **Style directions**, as part of the number guide.
5. **Our own live program**, designed from what the trial and the timing show.

The five-button score test does not depend on any of this and stays first for the orchestra.
