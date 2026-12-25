# Spikes: a model that stays loaded, for the playground (2026-12-25)

Kirill: "For now let's focus on playground. However run the spikes on how we are going to use the model (always-loaded idea)."
Nothing built here ships. The playground's first version needs only takes made in advance; its second version lets a visitor change something and hear a new take.

Known before the run:

- ComfyUI already stays running. We start it with `--cache-none`, so it forgets the model, the text and the guide after every take. That protected this PC's memory (an image model once filled it).
- Our timer looks once a second, so "4.0 s a take" is rounded up. Here time comes from ComfyUI's own start and end stamps.
- Every take also runs a lyric-coverage measurement (node 9), which a visitor does not need.
- A new sung guide took 110 to 144 s (famous tunes, 40 to 48 s long); checks 17 s a take on the blues.
- Licence: ACE-Step's code and model files are MIT, the page allows commercial use of the music (`docs/research/sources/2026-12-25-ace-step-licence/`).

## Results

**A: answer A1. We need no program of our own.** ComfyUI with its normal memory, that is without `--cache-none`, is enough.

| Cell | Takes | Typical take | Same as the stored take |
|---|---|---|---|
| as today (`none`) | 8 | 3.59 s | 8 of 8, every sample |
| as today, without the lyric measurement (`none_lean`) | 8 | 2.96 s | 8 of 8 |
| memory on (`keep`) | 8 | 1.44 s | 8 of 8 |
| memory on, without the measurement (`keep_lean`) | 8 | **0.90 s** | 8 of 8 |
| memory on, eight songs in turn (`mixed_lean`), from the ninth take | 56 | **0.88 s** (0.51-1.58) | 64 of 64 |

Songs of 20 to 101 s in several styles; the blues is 101.2 s. The first take of a server is left out: 7 to 26 s, while the model file is read from disk. In the mixed cell the first visit of a new song took 0.8 to 3.5 s.
DEMON needed about 0.7 s for the same blues, without writing through a server. The gap that matters was our own setting.
What a take spends now: generating 0.27 s, decoding 0.28 s, text 0.11 s, guide 0.13 s, the rest files and requests.

**B: answer B1.** Program memory 2.59 GB at take 20 and at take 60; card 6.8 GB all the time. 64 short jobs in one go, not a day of use. The high figure of 32 GB belongs to big image and video models, so `--cache-none` stays for those.

**C: two parts pass 40 % or come near, and both contain waste.** One voice build of `ode` (40 s), 111.4 s, against 109.7 s before; the parts are taken from the logs:

| Part | Time |
|---|---|
| Singing, first time: only its pitch line is used, the sound is thrown away | about 27 s |
| Singing, second time, with our vibrato: the one we keep | about 27 s |
| Three more starts of the singing program (words, sounds, pitch) | about 13 s |
| The piano performance network: a voice-only guide throws it away | 32 s |
| Mixing, twice | 8 s |
| All other steps | about 5 s |

So roughly 65 of the 111 s could be skipped for a voice-only guide: first singing, piano, one mix. About 45 s would be left. Not built, so not proven.
**Graphics card for the singing: not found out.** With the program's card setting on, the time was the same (25-26 s against 25 s) and card memory hardly moved, so it probably still used the processor. Not searched further.
Short-song test not done: the program's own log separates loading (2-4 s a start) from singing.

## What this means for the playground

- **First version:** nothing changes, takes are made in advance.
- **A visitor changes the style, the band or the seed:** possible live, about one second a take on this PC. Other cards not measured.
- **A visitor changes notes or words:** the voice is the slow part, today about two minutes. Made in advance, or later with the shorter build.
- **Checking** a take takes far longer than making it, so a live take is either played unchecked or gets a much smaller check.

## Spike A: ComfyUI with memory on

**Question:** how long does one take need, from request to finished file, when ComfyUI keeps the model and is asked for the same songs as before?
**Time-box:** 1 hour.
**Arrangement:** the Russian blues (101.2 s) workflow of `bl_new`, seeds 1-8. Cells: `none` (as today), `none_lean` (without node 9), `keep` (ComfyUI's default memory), `keep_lean`, and `mixed_lean` (memory on, 8 different songs in turn, so guide, words and description change every time, as with visitors). First take of each server start reported apart.
**Control:** the same seed must give the same samples as the stored `bl_new` files. `none` tests that the control itself can hold; one take with another seed must fail it.

| Answer | What it changes |
|---|---|
| A1. `mixed_lean` median at most 1.5 s, same samples | No program of our own for the playground. Use ComfyUI with memory on; drop the "own always-loaded program" from the backlog until something needs less than 1.5 s |
| A2. Same samples, but above 1.5 s | Look at which part costs the time; own program only if that part is ComfyUI's and not the model's |
| A3. Fast, samples differ, `none` repeats exactly | Memory changes the result: find out why before any use |
| A4. `none` does not repeat either | The control is broken: compare by words and notes instead; "repeatable takes" in our recipe is wrong and must be corrected |
| A5. It crashes or cannot be measured | Could not find out; keep `--cache-none` |

**Could falsify:** the backlog item "our own always-loaded ACE program".

## Spike B: does it stay inside the memory?

**Question:** does memory stop growing during 60 mixed takes with memory on?
**Time-box:** 30 minutes. **Arrangement:** the `mixed_lean` server goes on to 60 takes, 32 GB limit; program memory and card memory noted after every take. **Control:** the `none` cell's memory; and growth between take 20 and 60, not the first rise.

| Answer | What it changes |
|---|---|
| B1. Growth from take 20 to 60 under 1 GB, peak under 24 GB | Can run for a day on an office box with 32 GB; also use it for our own batches |
| B2. It grows, or peaks above 24 GB | Needs ComfyUI's limited memory setting or a restart every N takes |
| B3. Killed at the limit | Keep `--cache-none` for batches; the own program is back on the table |
| B4. Could not find out | as B3 |

**Could falsify:** "the office GPU box runs plain ComfyUI".

## Spike C: where does the voice's time go?

**Question:** which part of building one sung guide takes most of the 110-144 s?
**Time-box:** 1 hour. **Arrangement:** the famous-tune build `ode` (40 s) again in a separate folder, every command stamped. **Control:** the parts must add up to the whole within 5 %, and the whole must be near the 110 s measured before.

| Answer | What it changes |
|---|---|
| C1. Singing itself (the network) | Visitors may change only what is prepared in advance; anything sung is made ahead |
| C2. Starting programs and loading the voice again and again | A voice program that stays loaded is worth more than one for ACE; next spike there |
| C3. Our own Python steps | Ordinary clean-up of our scripts, no new program |
| C4. Spread evenly, no part above 40 % | No single fix; sung changes are made ahead |
| C5. Could not find out | Sung changes are made ahead |

**Could falsify:** the playground's second version "a visitor changes something and hears a new take", for anything sung.

## Changed before the run, after the second reader (`second-reader.md`)

- **All cells:** a fresh server each, and never the same song with the same seed twice inside a cell, so an old result cannot be handed back. A take whose sampler did not run counts as failed. The other seven songs do have stored takes to compare with.
- **A, tolerance:** "same" means every sample equal. Otherwise the largest difference is reported; below 0.001 of full scale counts as "same to the ear".
- **A, new answers:** A6 slow *and* different: treat as A3. A7 `none` repeats itself but not the stored file: something in the software changed since; compare `keep` with `none`.
- **B, limits:** old results are kept on purpose (about 39 MB of sound a take), so some growth is expected. B1 now reads: growth from take 20 to 60 no more than the kept sound explains (2 GB), program memory peak under 28 GB, card under 28 GB. New answer B5: the card runs out, the program lives: reserve card memory. If B2, repeat with `--cache-classic`.
- **C, control:** the singing program keeps old singing in a folder, so the run gets an empty one; the whole must be 90-130 s.
- **C, loading or singing:** both happen in one program, so a two-note song is sung too: its time is close to pure loading.
- **C, new answers:** C6 the piano (its network and its sound), which a voice-only guide throws away: skip it. If two parts pass 40 %, name both. C1 first leads to "can it sing on the graphics card?", since today it uses only the processor.

