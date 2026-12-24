# The parameter book

Every setting we can turn, along the path from score to finished song: where it comes from, what it changes, how to use it.

**This page is written by a script.** The entries live in `exp_output/number_guide/parameters/inventory.json`; the first part is `parameters-front.md`. After a code change run
`exp_output/number_guide/parameters/build_inventory.py`, `check_inventory.py` and `scripts/number_guide/build_parameter_book.py`. The checker confirms that every file and line still holds the setting and that every quoted
number stands in the cited document. It cannot check our reading of the evidence. For real runs copy settings from `docs/guides/ace-cover-production-recipe.md`; this book explains them.

## How to read an entry

- **Tested:** we compared at least two values, or checked the threshold on damaged audio. Often it is one comparison, not a full sweep.
- **Authors:** the value comes from the model's authors; we did not test it.
- **Inferred:** follows from the code or from other results.
- **Never tried:** we found no trace of a test. This is our list of possible improvements.
- **Does nothing here:** the setting exists in our workflow but has no effect. These stand in their own section, so nobody wastes time on them.

## What do you hear?

Try the first setting, change one thing at a time, and compare eight seeds. On one take, a word-recall difference below 0.03 can be chance.

| What you hear | Turn first | Then | Basis |
|---|---|---|---|
| A word or a line is missing | [Band in the guide](#band-in-the-guide): carved band, no holes under the voice | [Noised start K](#noised-start-k) 2 → 3; [Takes per song](#takes-per-song) | tested |
| A word is there but unclear | [Guide singer](#guide-singer): is the word clear in the guide itself? | [Stress marks in the lyrics](#stress-marks-in-the-lyrics), [Borrowed words with a hard e](#borrowed-words-with-a-hard-e) | tested |
| Wrong notes | [Noised start K](#noised-start-k) 2 → 3 | [Tessitura (median note of the tune)](#tessitura-median-note-of-the-tune), [Lowest sung note](#lowest-sung-note) | tested |
| It sounds too much like the guide | [Noised start K](#noised-start-k) down | [Band in the guide](#band-in-the-guide) | tested by numbers, not by ear |
| No swing | [Swing ratio](#swing-ratio) in the guide; the caption cannot do it | [Band in the guide](#band-in-the-guide) | tested |
| Long held notes, single stabs | the score, not the generator: [Longest syllable](#longest-syllable) | [Line length and notes per second](#line-length-and-notes-per-second) | Kirill's ear |
| Voice is breathy or whistling | [Tension](#tension), [Breathiness](#breathiness) of the guide | [Takes per song](#takes-per-song) | tested by numbers, small effect |
| Wrong instruments, too much room | [Caption](#caption) | [Band in the guide](#band-in-the-guide) | partly tested |
| Clicks | another seed: [Takes per song](#takes-per-song) | [Noised start K](#noised-start-k) 3 had slightly more clicks than 2 | tested, narrow |
| You like a take but want a small change | [Retake variation](#retake-variation) or [Repaint (group)](#repaint-group) | | never tried |

## The settings nobody has turned

Not ranked here; the ranked list of all ideas is on the [front page](README.md#ideas-ranked). All need a comparison on eight seeds, then an ear.

- **[DCW correction (group)](#dcw-correction-group).** A small correction after each step. The authors switch it on for our model; ComfyUI does not have it, so we run without it.
- **Push the words** in the seven heads that read them (see `findings.md`). A guess; first check whether low attention predicts lost words.
- **[Repaint (group)](#repaint-group).** Sing one lost line again instead of throwing the take away.
- **[ACE model file](#ace-model-file): the larger model** with 4 billion parameters.
- **[Speed limit and smoothing (group)](#speed-limit-and-smoothing-group).** A limit and a smoothing the authors suggest.
- **A small LoRA** on the word attention of layers 2-6: [Which layers learn](#which-layers-learn).
- **[Retake variation](#retake-variation).** Close cousins of a take you like.

**Tried on 2026-12-24 and closed** (`docs/research/2026-12-24-ace-sampler-experiments.md`): the Heun [Sampler](#sampler) and twice as many [Steps](#steps) give the same song for twice the work; [Chunk mask](#chunk-mask) 2 destroys the song.

## Where our own papers disagree

Found while collecting. Each needs a decision or a correction.

- **Guide in the start (K):** the recipe says 2 by default and "try both". All songs since 2026-12-23 used 3 only. By numbers 3 is better for melody and words. The blind listening set was never judged.
- **Melody gate:** it asks for a kappa of 0.50. Our recent songs, with either singer, have medians of 0.30-0.48. Either the gate or the songs are wrong.
- **English singer:** the recipe still says Awata, whose songs may not be sold. CHiAKi scored at least as well on words.
- **Seed ranking (`picks.py`):** it ignores lost words and the product's name, and reads K from the file name.
- **Time signature:** the guide builder loses it on the way to the generator. A song in 3/4 would be sent as 4/4. Harmless so far: all our covers are in 4.
- **Driver defaults** differ from the recipe (K 0, plain lyrics, four seeds, a caption that names a composer). Always pass the recipe's values.

## All settings at a glance

137 settings: 65 tested, 9 authors, 24 inferred, 39 never tried. 14 of them do nothing in our workflow.

**Score/style profile**

| Setting | Ours | Status |
|---|---|---|
| [Tessitura (median note of the tune)](#tessitura-median-note-of-the-tune) | 67 (G4) by the recipe; 64 (E4) in the code when nothing is passed | tested |
| [Lowest sung note](#lowest-sung-note) | E4 (rule in the recipe; no code enforces it) | tested |
| [Allowed voice range](#allowed-voice-range) | 57-81 (A3-A5) | inferred |
| [Allowed tempo](#allowed-tempo) | common practice 50-140, electro 115-130, jazz 55-240 | tested |
| [Line length and notes per second](#line-length-and-notes-per-second) | warn above 11 s per line or below 1.0 notes per second (a rule in a doc, not yet in code) | tested |
| [Longest syllable](#longest-syllable) | about 1 s; line end about 1.2 s (a rule in a doc, not in code) | inferred |
| [Shortest syllable of the product name](#shortest-syllable-of-the-product-name) | 0.4 s (a rule to test, not in code) | tested |
| [Shortest sung syllable](#shortest-sung-syllable) | 0.15 s; electro 0.11 s | inferred |
| [Swing ratio](#swing-ratio) | jazz: from the tempo curve 80 bpm 1.0, 100 bpm 1.5, 200 bpm 1.3 (about 1.44 at 132 bpm); 1.5 if no tempo | tested |
| [Shuffle ratio](#shuffle-ratio) | 2.0 | tested |
| [Voice behind the beat](#voice-behind-the-beat) | 20 ms | inferred |
| [Pushed notes](#pushed-notes) | at most 0.3; an eighth (blues) or an eighth and a sixteenth (jazz, electro) early | tested |
| [Allowed meters](#allowed-meters) | blues, jazz, electro, modal: 4/4 only; common practice also 2/4, 3/4, 6/8, 12/8 | inferred |
| [Chord, cadence and form rules (group)](#chord-cadence-and-form-rules-group) | see the Style records blues, jazz_standard, electro_swing, modal_soul_jazz | inferred |
| [Tune limits (group)](#tune-limits-group) | 0.75 / 12 / 15 / 0.8 / 0.80 / 10 s | inferred |
| [Breath notes](#breath-notes) | on; rest of at least half a beat; at most half a beat long | inferred |

**Lyrics**

| Setting | Ours | Status |
|---|---|---|
| [Stress marks in the lyrics](#stress-marks-in-the-lyrics) | acute for Russian, plain for English | tested |
| [Borrowed words with a hard e](#borrowed-words-with-a-hard-e) | one stem: флеш | tested |
| [Section tags](#section-tags) | the lyric file's own tags | tested |
| [Language label for ACE](#language-label-for-ace) | ru (the song's language) | tested |
| [Spelling of the product name (English)](#spelling-of-the-product-name-english) | Umka | tested |

**Guide singer**

| Setting | Ours | Status |
|---|---|---|
| [Guide singer](#guide-singer) | Russian: CHiAKi v1.8.1; English: Awata Weak v3 | tested |
| [Pitch expression (pexp)](#pitch-expression-pexp) | 60 (Russian), 100 (English) | tested |
| [Use the singer's pitch model](#use-the-singers-pitch-model) | true | tested |
| [Vowel fix for Awata](#vowel-fix-for-awata) | ru/x and ru/y, Awata only; not used for CHiAKi | tested |
| [Added vibrato (group)](#added-vibrato-group) | depth 20 cents (each note 16-24), 5-6 Hz, on notes of a quarter or longer, over the last 70 % of the note, … | tested |
| [Tension](#tension) | 0 for CHiAKi plain; -20 only when no voice config is given or in the softer version | tested |
| [Breathiness](#breathiness) | 0 (softer version: +25) | tested |
| [Other voice curves (group)](#other-voice-curves-group) | all at default | never tried |
| [Singer's own sampling steps](#singers-own-sampling-steps) | 20 / 40 / 10 | authors |
| [Singer's own randomness](#singers-own-randomness) | unseeded | inferred |

**Guide band and mix**

| Setting | Ours | Status |
|---|---|---|
| [Band in the guide](#band-in-the-guide) | carved band: jazz without bass, blues with the bass; texture guide | tested |
| [Carving depth](#carving-depth) | 10 dB | tested |
| [Carving shape (group)](#carving-shape-group) | 250-8000 Hz / 9 / 19 hops / -40 dB | tested |
| [Clearance gate (group)](#clearance-gate-group) | 6 dB, 10 %, 0.2 s, bands 300-3400, 1500-4000, 3000-8000 Hz | inferred |
| [Band level in the guide](#band-level-in-the-guide) | 0.5 | tested |
| [Drum level](#drum-level) | 6 dB under | tested |
| [Drum sounds and patterns (group)](#drum-sounds-and-patterns-group) | synthetic kit | inferred |
| [Bass, comping and boogie figures (group)](#bass-comping-and-boogie-figures-group) | bass velocity 80, chords 80/100, chords C3-C5 | inferred |
| [Strength of the band's answers](#strength-of-the-bands-answers) | velocity 104 (from 58) | inferred |
| [Reverb on the guide](#reverb-on-the-guide) | voice dry; the piano stem carries a plate reverb (1.0 s, -22 dB) | inferred |
| [Bars before and after the voice](#bars-before-and-after-the-voice) | 1 bar / 2 bars / 2 s | tested |
| [Guide is mono](#guide-is-mono) | mono copied to both sides | never tried |

**Sound-to-latent**

| Setting | Ours | Status |
|---|---|---|
| [Encoder jitter](#encoder-jitter) | off since 2026-12-24 (takes before that, chiA_s6 included, used the unseeded stock noise) | tested |
| [Jitter seed](#jitter-seed) | 0 (unused while jitter is off) | tested |
| [Latent grid](#latent-grid) | 48 kHz, 25 frames a second, 64 numbers | authors |
| [sample_latent switch](#sample_latent-switch) | true in stock; our node turns it off while encoding | tested |

**Codes**

| Setting | Ours | Status |
|---|---|---|
| [Cover strength](#cover-strength) | 1.0 | tested |
| [Codes (group)](#codes-group) | 5 a second; digit sizes 8, 8, 8, 5, 5, 5 | authors |
| [Different guides for codes and start](#different-guides-for-codes-and-start) | same guide for both | tested |
| [Rounding of the guide's codes](#rounding-of-the-guides-codes) | ComfyUI's | tested |
| [Chunk mask](#chunk-mask) | 1.0 everywhere (ComfyUI) | tested |

**Words and caption**

| Setting | Ours | Status |
|---|---|---|
| [Caption](#caption) | jazz: medium swing jazz standard, walking bass, brushes, jazz piano, dry close-mic female vocal, minimal … | tested |
| [Dry voice phrase](#dry-voice-phrase) | dry close-mic female vocal, minimal reverb, intimate | tested |
| [Tempo field](#tempo-field) | the guide's bpm (132 in the run) | never tried |
| [Key field](#key-field) | the guide's key; major or minor only (Dorian is sent as minor) | never tried |
| [Time signature field](#time-signature-field) | 4, also for 12/8 | never tried |
| [Length](#length) | the guide's length (65.64 s in the run) | tested |
| [Voice reference](#voice-reference) | none (silence) | tested |
| [ACE's planning model](#aces-planning-model) | false in covers, true for plain songs | authors |
| [Hidden instruction](#hidden-instruction) | Generate audio semantic tokens based on the given conditions: | never tried |

**Generator/sampler**

| Setting | Ours | Status |
|---|---|---|
| [ACE model file](#ace-model-file) | ace_step_1.5_turbo_aio.safetensors (the small, 2 billion number, turbo model) | never tried |
| [Noised start K](#noised-start-k) | 3 in all latest runs; the recipe's default is 2, with both for a new song; the driver's default is 0 | tested |
| [Steps](#steps) | 8 (with K=3 only 5 really run) | tested |
| [Sampler](#sampler) | euler | tested |
| [Scheduler](#scheduler) | simple: 1.0, 0.955, 0.9, 0.833, 0.75, 0.643, 0.5, 0.3 | never tried |
| [Guidance (cfg)](#guidance-cfg) | 1.0 = off | authors |
| [End step and leftover noise](#end-step-and-leftover-noise) | 10000 (run to the end); leftover noise off; add_noise on | tested |
| [Attention window](#attention-window) | 128 positions (about 10 s each way) | authors |
| [Number format](#number-format) | bf16 in the generator | tested |

**Latent-to-sound**

| Setting | Ours | Status |
|---|---|---|
| [Hidden volume guard](#hidden-volume-guard) | on, threshold 0.2, never turns up | inferred |
| [Decoding in pieces](#decoding-in-pieces) | not used | never tried |
| [Latent shift and rescale](#latent-shift-and-rescale) | not available in our graph (same as 0 and 1) | never tried |
| [File format](#file-format) | FLAC, 48 kHz stereo | inferred |

**Final loudness**

| Setting | Ours | Status |
|---|---|---|
| [Loudness of listening files](#loudness-of-listening-files) | -14 LUFS, or lower if one file lacks room | inferred |
| [Peak limit of listening files](#peak-limit-of-listening-files) | -1 dBFS, sample peak, no limiter | inferred |
| [Loudness of blind pairs](#loudness-of-blind-pairs) | -16 LUFS, first 40 s, 0.3 s fades | inferred |
| [MP3 quality](#mp3-quality) | 320k | inferred |
| [Raise the voice after the cover](#raise-the-voice-after-the-cover) | not in the pipeline; +4 dB worked once | tested |

**Judges and thresholds**

| Setting | Ours | Status |
|---|---|---|
| [Word score, English](#word-score-english) | at least 0.70 | tested |
| [Word score, Russian](#word-score-russian) | at least 0.55 (provisional) | tested |
| [Skipped or repeated lines](#skipped-or-repeated-lines) | 0 | tested |
| [Melody match (kappa)](#melody-match-kappa) | at least 0.50 | tested |
| [Gaps and silence (group)](#gaps-and-silence-group) | 8 s, 2 s, 5 s, 15 s, 5 s | tested |
| [Start loudness](#start-loudness) | at least -4 dB (provisional) | tested |
| [Highest register](#highest-register) | 76 (E5), provisional | tested |
| [Reverb length (two checks)](#reverb-length-two-checks) | 400 ms each | tested |
| [Metallic ringing](#metallic-ringing) | 12 dB | tested |
| [Buzz](#buzz) | 8 dB (provisional) | tested |
| [Clicks](#clicks) | 3 (provisional) | tested |
| [Line matching limits (group)](#line-matching-limits-group) | 0.6 / 0.34 / 0.67 / 0.6 | inferred |
| [Speech recognisers](#speech-recognisers) | GigaAM v4 for Russian, Whisper large-v3 for English | tested |
| [Dropout check](#dropout-check) | 34 dB under the loud level for 0.15 s or more; first and last 2 s ignored | tested |
| [ACE's own lyric score (group)](#aces-own-lyric-score-group) | flag a line under 0.5 coverage; 8 steps, seed 42 | tested |
| [Name check](#name-check) | both recognisers must hear it | tested |
| [Take ranking](#take-ranking) | no skipped lines, fewest failed gates, kappa over 0.5, fewest provisional failures, note hits, words | inferred |
| [Taste models](#taste-models) | reported, never a gate | tested |

**Seeds**

| Setting | Ours | Status |
|---|---|---|
| [Seed](#seed) | 1 to 8 (6 in the example run) | tested |
| [Takes per song](#takes-per-song) | 8 | tested |
| [Where the noise is drawn](#where-the-noise-is-drawn) | CPU | tested |
| [Vibrato seed](#vibrato-seed) | 0 | never tried |
| [Build seed](#build-seed) | 0 | never tried |

**Training/LoRA**

| Setting | Ours | Status |
|---|---|---|
| [LoRA rank and alpha](#lora-rank-and-alpha) | none trained; authors: rank 8, alpha 16 | never tried |
| [Which layers learn](#which-layers-learn) | authors: query, key, value and output of attention, all layers | never tried |
| [LoRA dropout](#lora-dropout) | authors: 0.1 | never tried |
| [LoKr settings (group)](#lokr-settings-group) | authors: 64 / 128, rate 0.03, 500 rounds | never tried |
| [Learning rate and warm-up](#learning-rate-and-warm-up) | authors: 0.0001 after 100 warm-up steps, adamw, cosine | never tried |
| [Rounds over the data](#rounds-over-the-data) | authors: 100 in code; tutorial 800 for 10-20 songs, 500 for about 100 | never tried |
| [Batch and accumulation](#batch-and-accumulation) | authors: 1, summed over 4 | never tried |
| [Which noise levels it trains on](#which-noise-levels-it-trains-on) | mean -0.4, spread 1.0 | never tried |
| [Text dropout](#text-dropout) | authors: 0.15 | never tried |
| [Longest training song](#longest-training-song) | authors: 240 | never tried |
| [LoRA strength when singing](#lora-strength-when-singing) | no LoRA loaded | never tried |

**Settings we never touch**

| Setting | Ours | Status |
|---|---|---|
| [DCW correction (group)](#dcw-correction-group) | missing in our graph | never tried |
| [Heun](#heun) | euler | tested |
| [Random steps (sde)](#random-steps-sde) | ode | never tried |
| [Own step list](#own-step-list) | none | never tried |
| [Speed limit and smoothing (group)](#speed-limit-and-smoothing-group) | missing in our graph | never tried |
| [Retake variation](#retake-variation) | missing in our graph | never tried |
| [Repaint (group)](#repaint-group) | missing in our graph | never tried |
| [Flow edit (group)](#flow-edit-group) | missing in our graph | never tried |
| [Lyric push](#lyric-push) | missing in our graph | never tried |
| [Author's final volume and fades](#authors-final-volume-and-fades) | missing in our graph | never tried |

## Score/style profile

### Tessitura (median note of the tune)

How high the tune sits: the build moves the song so its middle note lands here. *tested*

- **Our value:** 67 (G4) by the recipe; 64 (E4) in the code when nothing is passed.
- **Range:** MIDI note.
- **Set in** `scripts/music_symbolic/score.py:51`, **used in** `scripts/music_symbolic/build.py:312`; chosen by our tests.
- **Changes:** Whether ACE sings low notes at pitch, and how bright or strained the voice is.
- **Works together with:** [Noised start K](#noised-start-k), [Allowed voice range](#allowed-voice-range).
- **How to use it:** Pass --tessitura 67, or --transpose, and check that no sung note is below E4.
- **Too far when:** Too low: Russian notes come out several semitones up (A3 sung as A4). Too high: whole lines go missing.
- **Evidence:** hit rate 0.06-0.15 below E4: Russian against English voice on the same guide, no noised start (8 seeds). `docs/research/2026-12-21-ace-ru-cover-noised-start.md:31`
- **Evidence:** 0.63-0.86: the same low notes with K=2 (8 seeds). `docs/research/2026-12-21-ace-ru-cover-noised-start.md:32`
- **Evidence:** lines lost at G4: G4 against E4 guides, no noised start (4 seeds). `docs/research/2026-12-21-ace-ru-cover-noised-start.md:41`
- **Evidence:** kappa 0.31 to 0.58-0.67, ringing 14 to about 10 dB: E4 against G4 guides, English, no noised start (4-8 seeds). `exp_output/final_v3/report.md:71`
- **Note:** The code default (64) and the recipe (67) differ. 2026-12-21-ace-ru-cover-noised-start.md says G4 guides lose lines; that was at K=0. The recipe and the 2026-12-21 electro-swing doc are newer and use G4 with K=2 or 3.

### Lowest sung note

The floor for the written tune. *tested*

- **Our value:** E4 (rule in the recipe; no code enforces it).
- **Set in** `docs/guides/ace-cover-production-recipe.md:12`; chosen by our tests.
- **Changes:** Notes under the floor get lifted by ACE's Russian voice.
- **Works together with:** [Tessitura (median note of the tune)](#tessitura-median-note-of-the-tune), [Allowed voice range](#allowed-voice-range).
- **How to use it:** Check the draft by hand after transposing.
- **Too far when:** Verses that jump up although the score stays low.
- **Evidence:** hit rate 0.06-0.15: notes below about E4, Russian voice (8 seeds). `docs/research/2026-12-21-ace-ru-cover-noised-start.md:31`
- **Note:** The score gate (voice_range) allows notes down to A3; the floor lives only in the recipe.

### Allowed voice range

The lowest and highest note the composer may write. *inferred*

- **Our value:** 57-81 (A3-A5).
- **Set in** `scripts/music_spec/score_spec.py:23`, **used in** `scripts/music_spec/score_spec.py:23`; chosen by us.
- **Changes:** Refuses drafts outside the range.
- **How to use it:** Leave; use tessitura and the E4 floor for real covers.
- **Too far when:** Notes ACE cannot place.
- **Note:** Wider at the bottom than the recipe's E4 floor.

### Allowed tempo

Beats per minute a style accepts. *tested*

- **Our value:** common practice 50-140, electro 115-130, jazz 55-240.
- **Range:** per style.
- **Set in** `scripts/music_spec/styles.py:188`, **used in** `scripts/music_spec/styles.py:389`; chosen by us.
- **Changes:** Line length in seconds, syllable length, and how well ACE keeps the words.
- **Works together with:** [Line length and notes per second](#line-length-and-notes-per-second), [Shortest sung syllable](#shortest-sung-syllable).
- **How to use it:** For slow styles write more words per line instead of slowing down.
- **Too far when:** Lines longer than about 11 s lose words.
- **Evidence:** 0.509: blues word recall at 60 bpm (8 seeds). `docs/research/2026-12-22-ace-cover-input-math.md:340`
- **Evidence:** 0.688: the same blues re-drafted at 90 bpm (8 seeds). `docs/research/2026-12-22-ace-cover-input-math.md:342`

### Line length and notes per second

How long one sung line lasts and how densely it is filled. *tested*

- **Our value:** warn above 11 s per line or below 1.0 notes per second (a rule in a doc, not yet in code).
- **Set in** `docs/research/2026-12-22-ace-cover-input-math.md:347`; chosen by our tests.
- **Changes:** Whether ACE places the line at all.
- **Works together with:** [Allowed tempo](#allowed-tempo).
- **How to use it:** Add syllables or split the line; add band bars between lines.
- **Too far when:** The second line of a verse disappears.
- **Evidence:** 0.741 against 0.509: same guide stretched to 90 bpm against 60 (8 seeds). `docs/research/2026-12-22-ace-cover-input-math.md:343`
- **Evidence:** 0.812 against 0.696: short phrases with band answers against 4-bar lines (8 seeds). `docs/research/2026-12-23-long-vowels-and-barks.md:92`

### Longest syllable

How long one vowel may be held. *inferred*

- **Our value:** about 1 s; line end about 1.2 s (a rule in a doc, not in code).
- **Set in** `docs/research/2026-12-23-long-vowels-and-barks.md:43`; chosen by us.
- **Changes:** Whether singing sounds like speech in tune or like long wails.
- **Works together with:** [Allowed tempo](#allowed-tempo), [Added vibrato (group)](#added-vibrato-group).
- **How to use it:** Write more words or leave band bars.
- **Too far when:** Long held vowels, a lone stab before a hold.
- **Evidence:** 65 % of sung time on syllables over 1 s, recall 0.49: three songs side by side; a pattern, not a controlled test (3 songs). `docs/research/2026-12-23-long-vowels-and-barks.md:26`

### Shortest syllable of the product name

Minimum length for a word the song cannot lose. *tested*

- **Our value:** 0.4 s (a rule to test, not in code).
- **Set in** `docs/research/2026-12-23-long-vowels-and-barks.md:112`; chosen by our tests.
- **Changes:** Whether listeners hear the name.
- **How to use it:** Write even notes on the name and leave a gap after it.
- **Too far when:** The name merges with the next word.
- **Evidence:** 4 of 8 against 1 of 8: even notes on the name against 3+1 eighths (8 seeds; does not prove the gain). `docs/research/2026-12-23-long-vowels-and-barks.md:129`

### Shortest sung syllable

The composer refuses anything faster. *inferred*

- **Our value:** 0.15 s; electro 0.11 s.
- **Set in** `scripts/music_spec/styles.py:197`, **used in** `scripts/music_spec/score_spec.py:24`; chosen by us.
- **Changes:** How fast the patter may be.
- **Works together with:** [Allowed tempo](#allowed-tempo).
- **How to use it:** Leave.
- **Too far when:** Swallowed syllables.

### Swing ratio

How much longer the first of two eighth notes is. *tested*

- **Our value:** jazz: from the tempo curve 80 bpm 1.0, 100 bpm 1.5, 200 bpm 1.3 (about 1.44 at 132 bpm); 1.5 if no tempo.
- **Set in** `scripts/music_symbolic/feel.py:26`, **used in** `scripts/music_symbolic/feel.py:39`; chosen by us.
- **Changes:** The whole groove. ACE copies the guide's timing.
- **Works together with:** [Band in the guide](#band-in-the-guide), [Caption](#caption).
- **How to use it:** Change it in the score feel, then measure guide and cover.
- **Too far when:** Above 2 it turns into a shuffle; at 1.0 there is no swing.
- **Evidence:** 0.98-1.07: swing of ACE asked by caption only (4 seeds). `docs/research/2026-12-21-electro-swing-acceptance.md:52`
- **Evidence:** 1.55-1.74: covers of a guide swung at 1.5 (4 seeds). `docs/research/2026-12-21-electro-swing-acceptance.md:55`
- **Evidence:** 1.45: jazz cover from a guide at 1.39 (8 seeds). `docs/research/2026-12-22-fundamentals-acceptance-covers.md:27`

### Shuffle ratio

The blues version of swing: two to one. *tested*

- **Our value:** 2.0.
- **Set in** `scripts/music_symbolic/feel.py:20`, **used in** `scripts/music_symbolic/feel.py:20`; chosen by us.
- **Changes:** The blues groove.
- **How to use it:** Leave; write 12/8 if you want real triplets.
- **Too far when:** Stiff, mechanical limp.
- **Evidence:** 2.071: cover swing from a guide at 2.00 (8 seeds). `docs/research/2026-12-22-fundamentals-acceptance-covers.md:24`
- **Evidence:** 1.1-1.2 against 1.7: voice-only blues guides: covers flatten the shuffle (8 seeds). `docs/research/2026-12-22-ace-cover-input-math.md:347`
- **Note:** Covers of the full-band blues keep 2.07; voice-only blues covers flatten to 1.1-1.2 (both 2026-12-22). The band carries the groove.

### Voice behind the beat

Delay of the voice against the band in jazz. *inferred*

- **Our value:** 20 ms.
- **Set in** `scripts/music_symbolic/feel.py:28`, **used in** `scripts/music_symbolic/feel.py:95`; chosen by us.
- **Changes:** A relaxed feel.
- **How to use it:** Try 0-40 ms in one guide.
- **Too far when:** The singer sounds late.

### Pushed notes

Largest share of notes that may come early, and by how much. *tested*

- **Our value:** at most 0.3; an eighth (blues) or an eighth and a sixteenth (jazz, electro) early.
- **Set in** `scripts/music_spec/styles.py:310`, **used in** `scripts/music_spec/styles.py:347`; chosen by us.
- **Changes:** Syncopation.
- **How to use it:** Set in the style; ACE keeps it.
- **Too far when:** Words lose their beat.
- **Evidence:** 0.875: share of pushes at their early onset in covers (8 seeds). `docs/research/2026-12-21-electro-swing-acceptance.md:72`
- **Evidence:** not answered: blind listening pairs not filled in (8 pairs waiting). `docs/research/2026-12-21-electro-swing-acceptance.md:22`

### Allowed meters

Beats in a bar the styles accept. *inferred*

- **Our value:** blues, jazz, electro, modal: 4/4 only; common practice also 2/4, 3/4, 6/8, 12/8.
- **Set in** `scripts/music_spec/styles.py:185`, **used in** `scripts/music_symbolic/patterns.py:25`; chosen by us.
- **Changes:** Which songs can be built.
- **Works together with:** [Time signature field](#time-signature-field).
- **How to use it:** Write 12/8 blues as a 4/4 shuffle for now.
- **Too far when:** The build refuses.

### Chord, cadence and form rules (group)

Per style: which chords, endings, bars per line and forms are allowed; extensions, blue notes, outro chords. *inferred*

- **Our value:** see the Style records blues, jazz_standard, electro_swing, modal_soul_jazz.
- **Set in** `scripts/music_spec/styles.py:320`, **used in** `scripts/music_spec/styles.py:435`; chosen by us.
- **Changes:** Whether it sounds like the style.
- **How to use it:** Edit one style record; run the style regression script.
- **Too far when:** Every song sounds the same, or the validator refuses good drafts.
- **Evidence:** 0.857 against 0.887: same blues without and with blue notes: words only (8 seeds, p 0.23). `docs/research/2026-12-23-long-vowels-and-barks.md:201`

### Tune limits (group)

Step share of the skeleton 0.75, largest leap 12 semitones, range 15, stressed syllables on beats 0.8, in-key share 0.80, 10 s without a breath. *inferred*

- **Our value:** 0.75 / 12 / 15 / 0.8 / 0.80 / 10 s.
- **Set in** `scripts/music_spec/styles.py:181`, **used in** `scripts/music_spec/score_spec.py:26`; chosen by us.
- **Changes:** How singable the tune is.
- **How to use it:** Loosen one at a time for one style.
- **Too far when:** Good tunes get refused, or lumpy ones pass.

### Breath notes

A breath sound before a phrase if there is a rest. *inferred*

- **Our value:** on; rest of at least half a beat; at most half a beat long.
- **Set in** `scripts/music_symbolic/score.py:25`, **used in** `scripts/music_symbolic/build.py:310`; chosen by us.
- **Changes:** Human feel; small bursts before phrases.
- **How to use it:** --no-breaths for a test.
- **Too far when:** Breaths heard as clicks or bursts.
- **Evidence:** 33-39 dBFS down: guide voice at the same moments (one listening check). `docs/research/2026-12-23-long-vowels-and-barks.md:135`

## Lyrics

### Stress marks in the lyrics

Russian words get an accent mark on the stressed vowel before ACE reads them. *tested*

- **Our value:** acute for Russian, plain for English.
- **Elsewhere:** driver default: plain.
- **Range:** plain, acute, lengthen.
- **Set in** `exp_output/pipeline_runs/2026-12-23-jazz/scripts/covers_local.sh:6`, **used in** `scripts/music_spec/ace_lyrics.py:31`; chosen by our tests.
- **Changes:** Word stress and clarity.
- **Works together with:** [Guide singer](#guide-singer), [Noised start K](#noised-start-k).
- **How to use it:** Keep acute for Russian. The driver's own default is plain, so always pass it.
- **Too far when:** Doubled vowels (lengthen) sound dragged and cost words.
- **Evidence:** 0.36 to 0.57: plain against acute, cover without noised start (12 seeds). `exp_output/ace_stress/report.md:23`
- **Evidence:** 0.76 against 0.75 recall: acute against plain at K=2 (8 seeds). `exp_output/ace_ru_cover/report.md:53`
- **Evidence:** 0.30 against 0.23: acute against plain, blues K=3 (8 seeds). `docs/research/2026-12-22-fundamentals-acceptance-covers.md:71`
- **Note:** The stress study (2026-12-20/21) found a large gain at K=0; at K=2 (2026-12-21, newer) there is none. The recipe cites the newer doc as the reason for acute, but that doc lists lyric form under 'no effect'.

### Borrowed words with a hard e

Words sung with a hard consonant although Russian spelling suggests a soft one. *tested*

- **Our value:** one stem: флеш.
- **Set in** `scripts/music_spec/pronounce_ru.py:11`, **used in** `scripts/music_spec/pronounce_ru.py:18`; chosen by us.
- **Changes:** Guide and ACE both sing «флэшки».
- **How to use it:** Add a stem after checking the word with a person.
- **Too far when:** A wrong stem makes a normal word sound foreign.
- **Evidence:** 2392-2555 Hz to 1165-2313 Hz: vowel start (F2) before and after (3 old and 4 new takes). `docs/research/2026-12-23-long-vowels-and-barks.md:179`

### Section tags

Labels such as [verse] or [a] in the lyrics text. *tested*

- **Our value:** the lyric file's own tags.
- **Set in** `docs/research/2026-12-22-fundamentals-acceptance-covers.md:73`, **used in** `~/w/ComfyUI/comfy/text_encoders/ace15.py:228`; chosen by us.
- **Changes:** ACE's idea of the form.
- **How to use it:** Any style; keep a chorus tag.
- **Too far when:** ACE sings the label or treats the song as one block.
- **Evidence:** 0.125 against 0.091: [verse] tags against [a] tags in covers (8 seeds, within seed spread). `docs/research/2026-12-22-fundamentals-acceptance-covers.md:74`
- **Evidence:** 0.493 against 0.724 recall: no chorus tag against tags, plain ACE (8 against 16 songs). `exp_output/ace_pauses/report.md:75`

### Language label for ACE

Tells the text encoder which language the lyrics are in. *tested*

- **Our value:** ru (the song's language).
- **Elsewhere:** ComfyUI: en.
- **Range:** 50 or so languages.
- **Set in** `exp_output/fundamentals_acceptance/scripts/run_cover.py:118`, **used in** `~/w/ComfyUI/comfy/text_encoders/ace15.py:233`; chosen by us.
- **Changes:** Almost nothing in covers.
- **How to use it:** Leave equal to the song.
- **Too far when:** None seen.
- **Evidence:** no effect: ru against en label, Russian lyrics (4 seeds). `docs/research/2026-12-21-ace-ru-cover-noised-start.md:41`

### Spelling of the product name (English)

Umka or Oomka in the text for ACE. *tested*

- **Our value:** Umka.
- **Set in** `docs/research/2026-12-23-long-vowels-and-barks.md:208`; chosen by our tests.
- **Changes:** Which vowel is sung.
- **How to use it:** Decide by ear.
- **Too far when:** Listeners hear another word.
- **Evidence:** 0.869 against 0.870: Umka against Oomka (8 seeds each; the vowel check was void). `docs/research/2026-12-23-long-vowels-and-barks.md:210`

## Guide singer

### Guide singer

The synthetic voice that sings the score for ACE to follow. *tested*

- **Our value:** Russian: CHiAKi v1.8.1; English: Awata Weak v3.
- **Set in** `exp_output/guide_singers_ru/scripts/cfg_chi_pexp60.json:1`, **used in** `scripts/music_symbolic/ou_headless/Program.cs:7`; chosen by us.
- **Changes:** Timing, tone colour copied into the cover, and whether you may sell the song.
- **Works together with:** [Pitch expression (pexp)](#pitch-expression-pexp), [Noised start K](#noised-start-k).
- **How to use it:** CHiAKi for anything sold, with the credit line. Awata only for comparison.
- **Too far when:** Cover sounds like the synthetic singer.
- **Evidence:** .910 against .932: Awata against CHiAKi, Russian jazz K=3 (8 seeds). `docs/research/2026-12-23-chiaki-guide-retest.md:29`
- **Evidence:** .80 against .70: note starts, same songs (8 seeds). `docs/research/2026-12-23-chiaki-guide-retest.md:33`
- **Evidence:** .859 against .902: English, Awata against CHiAKi (8 seeds). `docs/research/2026-12-23-chiaki-guide-retest.md:59`
- **Note:** 2026-12-21-guide-singers-ru.md rejected CHiAKi and called Awata commercial-safe; both corrected 2026-12-23. The recipe's English row still names Awata, which may not be sold, though the 2026-12-24 English test puts CHiAKi at least level on words. 2026-12-21-ace-steered-pipeline.md still says Awata's licence allows commercial use.

### Pitch expression (pexp)

How much the singer's own pitch model bends the notes: 0 flat, 100 full. *tested*

- **Our value:** 60 (Russian), 100 (English).
- **Elsewhere:** OpenUtau 100.
- **Range:** 0-100.
- **Set in** `exp_output/guide_singers_ru/scripts/cfg_chi_pexp60.json:1`, **used in** `scripts/music_symbolic/ou_headless/Program.cs:84`; chosen by our tests.
- **Changes:** Human or robotic tune line.
- **Works together with:** [Use the singer's pitch model](#use-the-singers-pitch-model), [Added vibrato (group)](#added-vibrato-group).
- **How to use it:** 60 for Russian voices, 100 for English Awata.
- **Too far when:** Notes drift off pitch (over 15 cents).
- **Evidence:** 1.000 against 0.888: notes within 15 cents, guide only (1 song). `docs/research/2026-12-21-guide-singers-ru.md:45`
- **Evidence:** kappa 0.712 against 0.849 flat, ringing 10.0 against 12.5 dB: covers, English (4 seeds). `docs/research/2026-12-21-guide-pitch-model-en.md:36`
- **Evidence:** listener prefers pexp 100: Kirill's listening (3 baselines). `docs/research/2026-12-21-guide-pitch-model-en.md:50`

### Use the singer's pitch model

Switch: write the model's pitch curve into the song. *tested*

- **Our value:** true.
- **Elsewhere:** false in voice.py.
- **Set in** `exp_output/guide_singers_ru/scripts/cfg_chi_pexp60.json:1`, **used in** `scripts/music_symbolic/voice.py:40`; chosen by us.
- **Changes:** Without it the tune is a flat staircase.
- **How to use it:** Load it once, then remove the key before the second render or it wipes the vibrato.
- **Too far when:** Vibrato vanishes after the second render.
- **Evidence:** 3.9 to 13.6 cents of movement in notes: covers without and with pitch model (4 seeds). `docs/research/2026-12-21-guide-pitch-model-en.md:35`

### Vowel fix for Awata

Tells the pitch model that two Russian sounds are vowels. *tested*

- **Our value:** ru/x and ru/y, Awata only; not used for CHiAKi.
- **Set in** `exp_output/fundamentals_acceptance/scripts/cfg_ru_pexp60fix.json:1`, **used in** `scripts/music_symbolic/voice.py:45`; chosen by our tests.
- **Changes:** Pitch on those syllables.
- **How to use it:** Only with Awata in Russian.
- **Too far when:** Pitch jumps on ы and х.
- **Evidence:** 0.947: notes within 15 cents with the fix (1 song). `docs/research/2026-12-21-guide-pitch-ru-vowel-fix.md:43`

### Added vibrato (group)

A gentle wobble on held notes, added by our script. *tested*

- **Our value:** depth 20 cents (each note 16-24), 5-6 Hz, on notes of a quarter or longer, over the last 70 % of the note, seed 0.
- **Elsewhere:** 0 in guide.py's own synth.
- **Set in** `exp_output/fundamentals_acceptance/scripts/add_vibrato.py:23`, **used in** `exp_output/pipeline_runs/2026-12-23-jazz/scripts/build_voice.sh:12`; chosen by us.
- **Changes:** Life in long notes.
- **Works together with:** [Pitch expression (pexp)](#pitch-expression-pexp), [Longest syllable](#longest-syllable).
- **How to use it:** Keep it after the pitch load.
- **Too far when:** Opera wobble; tune errors.
- **Evidence:** kappa 0.710 against 0.712, ringing 10.7 against 10.0 dB: without and with vibrato (4 seeds). `docs/research/2026-12-21-guide-pitch-model-en.md:37`
- **Evidence:** recall 0.853 against 0.770: with against without, Russian (4 seeds). `docs/research/2026-12-21-guide-pitch-ru-vowel-fix.md:58`
- **Evidence:** not needed: Kirill's listening (English). `docs/research/2026-12-21-guide-pitch-model-en.md:52`

### Tension

Tight or relaxed voice. *tested*

- **Our value:** 0 for CHiAKi plain; -20 only when no voice config is given or in the softer version.
- **Elsewhere:** 0.
- **Range:** -100 to 100.
- **Set in** `scripts/music_symbolic/voice.py:155`, **used in** `scripts/music_symbolic/ou_headless/Program.cs:83`; chosen by our tests.
- **Changes:** Metallic edge and buzz.
- **Works together with:** [Breathiness](#breathiness).
- **How to use it:** Try -20 with breathiness +25 for a softer CHiAKi.
- **Too far when:** Too low: weak, breathy. Too high: metallic.
- **Evidence:** 7.1 against 6.3 dB: plain against softer CHiAKi in covers (8 seeds). `docs/research/2026-12-23-chiaki-guide-retest.md:35`
- **Evidence:** 0.35 to 0.23: build defaults changed together with tension -20 (1 song, four changes at once). `docs/research/2026-12-21-ace-steered-pipeline.md:66`
- **Note:** The recipe says plain until Kirill chooses. A build with no voice config silently uses -20.

### Breathiness

Air in the voice. *tested*

- **Our value:** 0 (softer version: +25).
- **Elsewhere:** 0.
- **Range:** -100 to 100 (100 = +12 dB).
- **Set in** `scripts/music_symbolic/ou_headless/Program.cs:83`, **used in** `exp_output/pipeline_runs/2026-12-23-jazz/scripts/build_voice.sh:4`; chosen by our tests.
- **Changes:** Softness.
- **How to use it:** Use together with tension.
- **Too far when:** Hiss, weak consonants.
- **Evidence:** .900 against .887: plain against softer, blues words (8 seeds). `docs/research/2026-12-23-chiaki-guide-retest.md:59`

### Other voice curves (group)

Gender, voicing, consonant speed, energy, loudness curve. *never tried*

- **Our value:** all at default.
- **Elsewhere:** genc 0, voic 100, velc 100, ene 0, dyn 0.
- **Set in** `scripts/music_symbolic/ou_headless/Program.cs:84`, **used in** `scripts/music_symbolic/ou_headless/Program.cs:87`; chosen by the model's authors.
- **Changes:** Age and size of the voice, consonant length.
- **How to use it:** Try consonant speed first: CHiAKi's note starts are late.
- **Too far when:** Cartoon voice, dropped consonants.
- **Evidence:** voicing 85: voicing was changed once, for Oktyabrina only (4 seeds). `docs/research/2026-12-21-guide-singers-ru.md:50`

### Singer's own sampling steps

How many passes the singing program makes for sound, variance and pitch. *authors*

- **Our value:** 20 / 40 / 10.
- **Elsewhere:** from CHiAKi's card.
- **Set in** `scripts/music_symbolic/ou_headless/Program.cs:216`, **used in** `scripts/music_symbolic/ou_headless/Program.cs:217`; chosen by the model's authors.
- **Changes:** Guide sound quality.
- **How to use it:** Leave.
- **Too far when:** Fewer: rough. More: only slower.

### Singer's own randomness

Each render of the guide draws new noise; there is no seed. *inferred*

- **Our value:** unseeded.
- **Set in** `docs/music-backlog.md:168`; chosen by the model's authors.
- **Changes:** Two builds of one song are never the same.
- **How to use it:** Render the voice once and reuse it for every comparison (build_voice.sh BASE_DRAFT).
- **Too far when:** A/B tests that differ only by luck.
- **Evidence:** fresh sample per render: observation (all arms). `docs/research/2026-12-21-guide-pitch-model-en.md:27`

## Guide band and mix

### Band in the guide

What plays under the guide singer. *tested*

- **Our value:** carved band: jazz without bass, blues with the bass; texture guide.
- **Elsewhere:** guide.py default: steady.
- **Range:** steady, build, electro, texture, none.
- **Set in** `exp_output/pipeline_runs/2026-12-23-jazz/scripts/build_voice.sh:20`, **used in** `scripts/music_symbolic/guide.py:47`; chosen by our tests.
- **Changes:** Groove, words, and holes in the pauses.
- **Works together with:** [Carving depth](#carving-depth), [Swing ratio](#swing-ratio).
- **How to use it:** Jazz: nobass_guide.py. Blues: fullband_guide.py. Check dropouts on the guide first.
- **Too far when:** Full uncarved band: words vanish. Voice only: silent holes.
- **Evidence:** 0.09, carved 0.65, voice only 0.82: word recall on the old jazz, K=3 (8 seeds). `docs/research/2026-12-22-ace-cover-input-math.md:198`
- **Evidence:** 0.914 against 0.936; dropouts 0 of 8 against 8 of 8: carved band against voice only, new jazz (8 seeds). `docs/research/2026-12-23-long-vowels-and-barks.md:77`
- **Evidence:** 0.900 against 0.887; dropouts 0-2 against 19-31: blues with bass against without (8 seeds). `docs/research/2026-12-23-long-vowels-and-barks.md:133`
- **Note:** 2026-12-22-ace-cover-input-math.md keeps voice-only guides for band styles; 2026-12-23-long-vowels-and-barks.md (newer) and the recipe's first row use the carved band. The recipe still holds both rows, and its older row says the carved band on the old jazz dropped out in 3 of 8 takes; the 2026-12-23 correction in the long-vowels doc makes that 4 of 8 (6 of 8 counting the whole take).

### Carving depth

Where the voice sings, the band is turned down until it is this much quieter. *tested*

- **Our value:** 10 dB.
- **Set in** `scripts/music_symbolic/guide.py:48`, **used in** `scripts/music_symbolic/guide.py:19`; chosen by us.
- **Changes:** Words against groove.
- **Works together with:** [Band in the guide](#band-in-the-guide), [Carving shape (group)](#carving-shape-group).
- **How to use it:** Only 10 dB was ever tried; test 6 and 15.
- **Too far when:** Too deep: band pumps. Too shallow: words lost.
- **Evidence:** 0.65 against 0.09: carving on against off; the depth itself was never varied (8 seeds). `docs/research/2026-12-22-ace-cover-input-math.md:200`

### Carving shape (group)

Which pitches and times are carved: 250-8000 Hz, averaged over 9 bins, spread 50 ms each way, floor -40 dB. *tested*

- **Our value:** 250-8000 Hz / 9 / 19 hops / -40 dB.
- **Set in** `scripts/music_symbolic/guide.py:52`, **used in** `scripts/music_symbolic/guide.py:53`; chosen by us.
- **Changes:** How natural the ducking sounds.
- **How to use it:** Range from 0 Hz was tried once (bass ducked too).
- **Too far when:** Audible pumping.
- **Evidence:** 0.694 against 0.647: 0-8 kHz against 250-8000 Hz (8 seeds; within noise). `docs/research/2026-12-22-ace-cover-input-math.md:223`

### Clearance gate (group)

Checks that the voice leads the band by 6 dB in three bands, in all but 10 % of 0.2 s windows. *inferred*

- **Our value:** 6 dB, 10 %, 0.2 s, bands 300-3400, 1500-4000, 3000-8000 Hz.
- **Set in** `scripts/music_symbolic/guide.py:62`, **used in** `scripts/music_symbolic/guide.py:63`; chosen by us.
- **Changes:** Stops a guide that would lose the words.
- **Works together with:** [Carving depth](#carving-depth).
- **How to use it:** Read `clearance` in the guide file.
- **Too far when:** Gate passes but words still go: tighten.
- **Evidence:** 16.4 dB: the lost-words jazz had drums this much over the voice at 3-8 kHz (1 guide). `docs/research/2026-12-22-ace-cover-input-math.md:66`

### Band level in the guide

The band is scaled to half its peak before carving; voice at 0.89 peak. *tested*

- **Our value:** 0.5.
- **Set in** `scripts/music_symbolic/guide.py:386`, **used in** `scripts/music_symbolic/guide.py:105`; chosen by us.
- **Changes:** Loudness balance ACE hears.
- **How to use it:** Leave; carve instead.
- **Too far when:** Loud: words go. Silent: holes.
- **Evidence:** 0.64 against 0.09: whole band 12 dB down, uncarved (8 seeds). `docs/research/2026-12-22-ace-cover-input-math.md:199`

### Drum level

Drums sit this far under the voice. *tested*

- **Our value:** 6 dB under.
- **Set in** `scripts/music_symbolic/guide.py:46`, **used in** `scripts/music_symbolic/stages_audio.py:19`; chosen by us.
- **Changes:** Beat strength; cymbal noise covers consonants.
- **Works together with:** [Drum sounds and patterns (group)](#drum-sounds-and-patterns-group).
- **How to use it:** Lower the cymbals, not the kick, if words go.
- **Too far when:** s, t, k sounds missing.
- **Evidence:** 0.31 against 0.82: drums plus voice against voice only (8 seeds). `docs/research/2026-12-22-ace-cover-input-math.md:69`

### Drum sounds and patterns (group)

Our own synthetic drums: kick 0.30 s, ride 0.9 s with metallic partials, fixed patterns and strengths. *inferred*

- **Our value:** synthetic kit.
- **Set in** `scripts/music_symbolic/drums.py:73`, **used in** `scripts/music_symbolic/patterns.py:448`; chosen by us.
- **Changes:** How the cover's drums sound at K=3.
- **How to use it:** Replace with sampled drums if the cover copies the synthetic sound.
- **Too far when:** Hissy, toy-like drums in the cover.

### Bass, comping and boogie figures (group)

Note ranges and strengths of the walking bass, piano chords, boogie and left hand. *inferred*

- **Our value:** bass velocity 80, chords 80/100, chords C3-C5.
- **Set in** `scripts/music_symbolic/patterns.py:278`, **used in** `scripts/music_symbolic/patterns.py:26`; chosen by us.
- **Changes:** Style of the band.
- **How to use it:** Change with the score, not here.
- **Too far when:** Muddy piano under the voice.

### Strength of the band's answers

How hard the piano plays between sung lines in the blues. *inferred*

- **Our value:** velocity 104 (from 58).
- **Set in** `exp_output/pipeline_runs/2026-12-23-blues/scripts/fullband_guide.py:9`, **used in** `exp_output/pipeline_runs/2026-12-23-blues/scripts/fullband_guide.py:13`; chosen by us.
- **Changes:** Fills the pauses.
- **How to use it:** Leave.
- **Too far when:** The piano jumps out.
- **Note:** Lives only in a run folder, not in scripts/.

### Reverb on the guide

Room sound. *inferred*

- **Our value:** voice dry; the piano stem carries a plate reverb (1.0 s, -22 dB).
- **Set in** `scripts/music_symbolic/stages_audio.py:279`, **used in** `scripts/music_symbolic/build.py:320`; chosen by us.
- **Changes:** ACE copies the room.
- **Works together with:** [Caption](#caption).
- **How to use it:** Keep the voice dry.
- **Too far when:** Washed-out cover.
- **Evidence:** CER 0.35 to 0.23: plate instead of older reverb, with three other changes (1 song). `docs/research/2026-12-21-ace-steered-pipeline.md:65`

### Bars before and after the voice

One bar of band first, two bars after, plus 2 s fade. *tested*

- **Our value:** 1 bar / 2 bars / 2 s.
- **Set in** `scripts/music_symbolic/guide.py:361`, **used in** `scripts/music_symbolic/guide.py:369`; chosen by us.
- **Changes:** How soon the singing starts.
- **How to use it:** One bar is enough.
- **Too far when:** Long silent start or cut ending.
- **Evidence:** fixes the weak start: observation (not counted). `docs/research/2026-12-21-ace-steered-pipeline.md:61`

### Guide is mono

Same sound left and right, 48 kHz. *never tried*

- **Our value:** mono copied to both sides.
- **Set in** `scripts/music_symbolic/guide.py:396`, **used in** `scripts/music_symbolic/guide.py:394`; chosen by us.
- **Changes:** Perhaps how wide the cover is.
- **Works together with:** [Noised start K](#noised-start-k).
- **How to use it:** Try real stereo piano once.
- **Too far when:** Narrow cover.

## Sound-to-latent

### Encoder jitter

A hidden noise the audio encoder adds to the guide. *tested*

- **Our value:** off since 2026-12-24 (takes before that, chiA_s6 included, used the unseeded stock noise).
- **Elsewhere:** ComfyUI and upstream: on, unseeded.
- **Range:** off, a number, stock.
- **Set in** `exp_output/fundamentals_acceptance/scripts/run_cover.py:126`, **used in** `~/w/ComfyUI/custom_nodes/ace_cover_control/cover_core.py:47`; chosen by us.
- **Changes:** Whether the same seed gives the same song.
- **Works together with:** [Seed](#seed).
- **How to use it:** off for work; a number for repeatable noise; stock only to get close to an old take.
- **Too far when:** You cannot repeat a take you liked.
- **Evidence:** 0.0003 against 1.02: size of the noise and of the guide's latent (1 guide). `docs/number-guide/findings.md:11`
- **Evidence:** 0.93-0.97: sound correlation between jitter versions of the same seed (8 seeds). `docs/number-guide/findings.md:14`
- **Evidence:** bit-identical: repeats after restarts (live server test). `docs/number-guide/findings.md:22`
- **Note:** An earlier version of findings.md gave the noise as 0.00045; the current text says 0.0003, as 2026-12-21-ace-direct-conditioning.md did.

### Jitter seed

The number behind repeatable jitter. *tested*

- **Our value:** 0 (unused while jitter is off).
- **Set in** `~/w/ComfyUI/custom_nodes/ace_cover_control/__init__.py:92`, **used in** `~/w/ComfyUI/custom_nodes/ace_cover_control/__init__.py:97`; chosen by us.
- **Changes:** Tiny changes between takes.
- **Works together with:** [Encoder jitter](#encoder-jitter).
- **How to use it:** Use --jitter 7 to get a close cousin of a good take.
- **Too far when:** -.
- **Evidence:** 0.98-0.995: latents across jitter versions (8 seeds). `docs/number-guide/findings.md:14`

### Latent grid

The encoder turns 1,920 sound samples (0.04 s) into one frame of 64 numbers. *authors*

- **Our value:** 48 kHz, 25 frames a second, 64 numbers.
- **Set in** `ACE-Step-1.5/acestep/core/generation/handler/conditioning_masks.py:55`, **used in** `~/w/ComfyUI/comfy/ldm/audio/autoencoder.py:254`; chosen by the model's authors.
- **Changes:** The finest timing ACE can follow: 40 ms.
- **How to use it:** Fixed.
- **Too far when:** -.

### sample_latent switch

The line in ComfyUI that decides between the mean and mean plus noise. *tested*

- **Our value:** true in stock; our node turns it off while encoding.
- **Set in** `~/w/ComfyUI/comfy/ldm/audio/autoencoder.py:265`, **used in** `~/w/ComfyUI/comfy/ldm/audio/autoencoder.py:14`; chosen by ComfyUI.
- **Changes:** Source of the jitter.
- **Works together with:** [Encoder jitter](#encoder-jitter).
- **How to use it:** Use our encode node.
- **Too far when:** -.
- **Evidence:** 99.5-100 %: sampled against mean encoding (31 clips). `docs/research/2026-12-21-ace-direct-conditioning.md:22`

## Codes

### Cover strength

For what share of the steps ACE sees the guide's codes. *tested*

- **Our value:** 1.0.
- **Elsewhere:** 1.0.
- **Range:** 0-1.
- **Set in** `exp_output/fundamentals_acceptance/scripts/run_cover.py:121`, **used in** `~/w/ComfyUI/custom_nodes/ace_cover_control/cover_core.py:76`; chosen by our tests.
- **Changes:** How closely tune and words follow the guide.
- **Works together with:** [Noised start K](#noised-start-k), [Steps](#steps).
- **How to use it:** Keep 1.0. Lower only to free the arrangement.
- **Too far when:** At 0.5 words fall apart; at 0 there is no cover.
- **Evidence:** 0.89 / 0.35 at 0.85; 0.91 / 0.31 at 1.0; 0.88 / 0.30 at 0.70: recall / kappa by strength, no noised start (4 seeds each). `exp_output/final_v3/report.md:149`
- **Evidence:** 0.545 against 0.638: notes on pitch at 0.5 against 1.0 (1 seed). `exp_output/ace_cover/report.md:98`
- **Evidence:** kappa 0.085, recall 0.057: strength 0 (4 seeds). `exp_output/ace_ru_cover/report.md:238`
- **Note:** 2026-12-21-ace-steered-pipeline.md says 0.5 destroys the words; final_v3 shows 0.70-1.0 make no difference, all without a noised start. Never run below 1.0 together with K=2 or 3. 2026-12-22-ace-cover-input-math.md says that at K=3 any strength under 0.5 means the hints are never used; the code (and upstream) count the share on the 5 steps left, so 0.4 still gives 2 steps.

### Codes (group)

Every 0.2 s of guide becomes one of 64,000 codes, six digits. *authors*

- **Our value:** 5 a second; digit sizes 8, 8, 8, 5, 5, 5.
- **Set in** `~/w/ComfyUI/comfy/ldm/ace/ace_step15.py:1028`, **used in** `~/w/ComfyUI/comfy/ldm/ace/ace_step15.py:937`; chosen by the model's authors.
- **Changes:** What of the guide survives: half-octave pitch, onsets, texture.
- **How to use it:** Fixed. Do not decode codes by number in bf16.
- **Too far when:** Garbled guide: almost no voice.
- **Evidence:** 48 % from digits 0+2, 18 % from the others: how well digits name the sung note (31 clips). `docs/research/2026-12-21-ace-direct-conditioning.md:62`
- **Evidence:** 1-3 % voiced: takes with the number-decoding bug (first takes). `exp_output/ace_cover/report.md:49`

### Different guides for codes and start

Codes from one guide, the noised start from another. *tested*

- **Our value:** same guide for both.
- **Set in** `exp_output/fundamentals_acceptance/scripts/run_cover.py:94`, **used in** `~/w/ComfyUI/custom_nodes/ace_cover_control/__init__.py:40`; chosen by us.
- **Changes:** Words against groove.
- **Works together with:** [Noised start K](#noised-start-k).
- **How to use it:** No gain found; leave.
- **Too far when:** Words and band disagree.
- **Evidence:** 0.716 and 0.694 against 0.705: two ways to split, against one guide (8 seeds). `docs/research/2026-12-22-ace-cover-input-math.md:236`

### Rounding of the guide's codes

How six numbers become one of 64,000 codes: squash twice (ComfyUI) or squash once and clip (ACE's authors). *tested*

- **Our value:** ComfyUI's.
- **Elsewhere:** authors: squash and clip.
- **Set in** `~/w/ComfyUI/comfy/ldm/ace/ace_step15.py:794`, **used in** `~/w/ComfyUI/custom_nodes/ace_cover_control/cover_core.py:155`; chosen by ComfyUI.
- **Changes:** Which notes and sounds the hints describe: only 0.6 % of the codes agree.
- **Works together with:** [Cover strength](#cover-strength).
- **How to use it:** Keep ComfyUI's until Kirill has listened. The authors' way helped the tune in two jazz songs a little, hurt the blues and raised the buzz in all three.
- **Too far when:** Blues: words .89 to .85 and notes right 87 to 80 % with the authors' way.
- **Evidence:** .89 against .85: ComfyUI's against the authors', Russian blues (8 seeds). `docs/research/2026-12-24-comfyui-code-rounding.md:39`

### Chunk mask

A row of numbers telling ACE which frames to write anew. *tested*

- **Our value:** 1.0 everywhere (ComfyUI).
- **Elsewhere:** 1; the authors' code writes 2 into a true/false tensor, where it becomes 1.
- **Range:** 0, 1.
- **Set in** `~/w/ComfyUI/comfy/ldm/ace/ace_step15.py:1137`, **used in** `~/w/ComfyUI/custom_nodes/ace_cover_control/cover_core.py:182`; chosen by ComfyUI.
- **Changes:** Whether the generator works at all: 2 destroys the song.
- **How to use it:** Keep 1. Use 0 only for parts to keep, when repaint is built.
- **Too far when:** No words and no tune.
- **Evidence:** recall 0.00 against 0.94, SongEval 1.70 against 4.11: 2 against 1 (8 seeds). `docs/research/2026-12-24-ace-sampler-experiments.md:38`
- **Evidence:** 1.0 against 2.0: noted as open since the first review. `exp_output/ace_cover/report.md:45`

## Words and caption

### Caption

The text describing the music. *tested*

- **Our value:** jazz: medium swing jazz standard, walking bass, brushes, jazz piano, dry close-mic female vocal, minimal reverb, intimate, 132 bpm.
- **Elsewhere:** driver default capA_dry.
- **Set in** `exp_output/final_v3/scripts/ace_common.py:52`, **used in** `exp_output/fundamentals_acceptance/scripts/run_cover.py:63`; chosen by us.
- **Changes:** Voice, instruments, room. Not swing.
- **Works together with:** [Band in the guide](#band-in-the-guide).
- **How to use it:** Genre and instrument words plus the dry voice phrase; no artist names.
- **Too far when:** Invented band, reverb.
- **Evidence:** +0.2 recall: neutral against band caption, old jazz (8 seeds). `docs/research/2026-12-22-ace-cover-input-math.md:55`
- **Evidence:** 0.50 against 0.51: the same in blues (8 seeds). `docs/research/2026-12-22-ace-cover-input-math.md:326`
- **Evidence:** 1-2 %: share of attention in the layers that read words (1 take per song). `docs/number-guide/findings.md:70`
- **Note:** The explanation in 2026-12-22-ace-cover-input-math.md (caption steals attention) was weakened on 2026-12-24. The driver's default caption names Chopin, against the no-names rule.

### Dry voice phrase

Words that ask for little room sound. *tested*

- **Our value:** dry close-mic female vocal, minimal reverb, intimate.
- **Set in** `exp_output/final_v3/scripts/ace_common.py:30`, **used in** `exp_output/final_v3/scripts/ace_common.py:51`; chosen by our tests.
- **Changes:** Reverb; also fixes a female voice.
- **How to use it:** Edit here to ask for another voice.
- **Too far when:** Boxy or whispered voice.
- **Evidence:** no gain in notes: drier caption at K=2 (4 seeds). `docs/research/2026-12-21-electro-swing-acceptance.md:62`
- **Evidence:** no effect: low voice words on Russian low notes (4 seeds). `docs/research/2026-12-21-ace-ru-cover-noised-start.md:40`

### Tempo field

Beats per minute told to the text encoder; also written in the caption. *never tried*

- **Our value:** the guide's bpm (132 in the run).
- **Elsewhere:** 120.
- **Range:** 10-300.
- **Set in** `exp_output/fundamentals_acceptance/scripts/run_cover.py:66`, **used in** `~/w/ComfyUI/comfy/text_encoders/ace15.py:211`; chosen by us.
- **Changes:** A hint; the guide sets the real tempo.
- **How to use it:** Always the guide's value.
- **Too far when:** Possible drift if it disagrees.

### Key field

The key told to the text encoder. *never tried*

- **Our value:** the guide's key; major or minor only (Dorian is sent as minor).
- **Range:** 24 keys.
- **Set in** `exp_output/fundamentals_acceptance/scripts/run_cover.py:67`, **used in** `~/w/ComfyUI/comfy/text_encoders/ace15.py:223`; chosen by us.
- **Changes:** A hint.
- **How to use it:** Leave automatic.
- **Too far when:** None seen.

### Time signature field

Beats per bar told to the text encoder. *never tried*

- **Our value:** 4, also for 12/8.
- **Range:** 2, 3, 4, 6.
- **Set in** `exp_output/fundamentals_acceptance/scripts/run_cover.py:67`, **used in** `~/w/ComfyUI/comfy_extras/nodes_ace.py:44`; chosen by us.
- **Changes:** A hint.
- **How to use it:** Leave for 4/4 songs.
- **Too far when:** None seen.
- **Note:** make_guides.py's *_full.json drops the field, and the driver does not pass the meter to the caption, so a 3/4 or 6/8 song would silently be sent as 4.

### Length

Song length in seconds, also told to the text encoder. *tested*

- **Our value:** the guide's length (65.64 s in the run).
- **Elsewhere:** 120.
- **Set in** `exp_output/fundamentals_acceptance/scripts/run_cover.py:62`, **used in** `~/w/ComfyUI/comfy/text_encoders/ace15.py:243`; chosen by us.
- **Changes:** In covers only a hint: the guide's latent fixes the length. In plain ACE it decides gaps and pace.
- **Works together with:** [Length rule for plain ACE](#length-rule-for-plain-ace).
- **How to use it:** Covers: automatic. Plain ACE: 72 s for the short song.
- **Too far when:** Plain ACE: long silences.
- **Evidence:** 8 of 16 against 0 of 8: 72 s against 120 s, plain ACE (16 and 8 songs). `exp_output/ace_pauses/report.md:72`

### Voice reference

A recording whose voice ACE should imitate. *tested*

- **Our value:** none (silence).
- **Range:** none, reference, guide.
- **Set in** `exp_output/fundamentals_acceptance/scripts/run_cover.py:123`, **used in** `~/w/ComfyUI/custom_nodes/ace_cover_control/cover_core.py:106`; chosen by our tests.
- **Changes:** The singer's tone, in theory.
- **Works together with:** [Part of the voice reference](#part-of-the-voice-reference).
- **How to use it:** Measured several times without effect on tune or words; judge the voice by ear before dropping it.
- **Too far when:** Voice of the reference and its room.
- **Evidence:** kappa 0.474, recall 0.467: with reference, excerpt at K=0 (4 seeds). `exp_output/ace_ru_cover/report.md:241`
- **Evidence:** same as without: K=2, ACE's own voice as reference (4 seeds). `docs/research/2026-12-21-spike-no-synthetic-voice.md:31`
- **Evidence:** kappa 0.34 against 0.32: with against without, strength 1.0 (4 seeds). `exp_output/final_v3/report.md:162`
- **Evidence:** kappa 0.19 against 0.33: with against without, strength 0.85 (4 seeds). `exp_output/final_v3/report.md:75`
- **Note:** final_v3 blames the reference for a drop to kappa 0.19, but its own table shows the drop only at strength 0.85, not at 1.0; the later Russian and K=2 tests found no effect.

### ACE's planning model

Lets a language model write the codes instead of the guide. *authors*

- **Our value:** false in covers, true for plain songs.
- **Elsewhere:** true.
- **Set in** `exp_output/fundamentals_acceptance/scripts/run_cover.py:67`, **used in** `~/w/ComfyUI/comfy/text_encoders/ace15.py:236`; chosen by us.
- **Changes:** In covers the guide does this job.
- **How to use it:** Leave.
- **Too far when:** -.

### Hidden instruction

A fixed sentence put before every caption. *never tried*

- **Our value:** Generate audio semantic tokens based on the given conditions:.
- **Elsewhere:** upstream plain songs: Fill the audio semantic mask.
- **Set in** `~/w/ComfyUI/comfy/text_encoders/ace15.py:263`, **used in** `ACE-Step-1.5/acestep/constants.py:131`; chosen by ComfyUI.
- **Changes:** Correct for covers; wrong one for plain songs and for steps after cover strength ends.
- **Works together with:** [Cover strength](#cover-strength).
- **How to use it:** Cannot be set in the node.
- **Too far when:** -.

## Generator/sampler

### ACE model file

Which trained model sings. *never tried*

- **Our value:** ace_step_1.5_turbo_aio.safetensors (the small, 2 billion number, turbo model).
- **Range:** turbo, sft, base, each also in xl.
- **Set in** `exp_output/fundamentals_acceptance/scripts/run_cover.py:64`, **used in** `~/w/ComfyUI/comfy/supported_models.py:2386`; chosen by us.
- **Changes:** Everything.
- **Works together with:** [Steps](#steps), [Guidance (cfg)](#guidance-cfg).
- **How to use it:** A 4-billion turbo exists (xl-turbo, same 8 steps).
- **Too far when:** -.

### Noised start K

Skip the first K steps and begin from the guide's own sound mixed with noise. *tested*

- **Our value:** 3 in all latest runs; the recipe's default is 2, with both for a new song; the driver's default is 0.
- **Elsewhere:** upstream cover_noise_strength 0.0.
- **Range:** 0-7.
- **Set in** `exp_output/pipeline_runs/2026-12-23-jazz/scripts/covers_local.sh:6`, **used in** `~/w/ComfyUI/nodes.py:1649`; chosen by our tests.
- **Changes:** How tightly tune, word places and tone follow the guide. K=2 keeps about 10 % guide, K=3 17 %.
- **Works together with:** [Cover strength](#cover-strength), [Shift](#shift), [Guide singer](#guide-singer).
- **How to use it:** Run K=2 and K=3 with the same seeds. K=3 for fast or busy tunes.
- **Too far when:** Higher: the guide's voice and synthetic band show through. Lower: low notes jump, notes go missing.
- **Evidence:** 0.863 against 0.744: note hits K=3 against K=2 at 122 bpm, English (8 seeds). `docs/research/2026-12-21-electro-swing-acceptance.md:72`
- **Evidence:** hits 0.921 to 0.984, recall 0.868 to 0.927, skipped 16 to 4: K=2 to K=3, Russian (8 seeds). `docs/research/2026-12-21-ace-k3-production.md:44`
- **Evidence:** hits 0.922 to 0.986, recall 0.950 to 0.956: K=2 to K=3, English (8 seeds). `docs/research/2026-12-21-ace-k3-production.md:46`
- **Evidence:** kappa 0.22 to 0.775: K=0 to K=2 (8 seeds). `docs/research/2026-12-21-ace-ru-cover-noised-start.md:20`
- **Evidence:** 0.59: K=1 (4 seeds). `docs/research/2026-12-21-ace-ru-cover-noised-start.md:25`
- **Note:** The recipe says K=2 by default and both for new songs; jazz, blues and English runs of 2026-12-23/24 ran K=3 only. The blind listening test meant to settle it is not filled in.

### Steps

How many times the generator refines the sound. *tested*

- **Our value:** 8 (with K=3 only 5 really run).
- **Elsewhere:** 8 (turbo accepts 1-20).
- **Range:** 1-20 for turbo.
- **Set in** `exp_output/final_v3/scripts/run_ace.py:30`, **used in** `exp_output/fundamentals_acceptance/scripts/run_cover.py:95`; chosen by the model's authors.
- **Changes:** Detail and time.
- **Works together with:** [Noised start K](#noised-start-k), [Shift](#shift).
- **How to use it:** Keep 8. More steps from the same start noise gave the same song.
- **Too far when:** Twice the work without gain.
- **Evidence:** recall 0.93 against 0.94, SongEval 4.06 against 4.11: 16 steps against 8, same start noise (8 seeds). `docs/research/2026-12-24-ace-sampler-experiments.md:37`

### Sampler

The rule for one step. *tested*

- **Our value:** euler.
- **Elsewhere:** euler.
- **Range:** upstream euler or heun; ComfyUI has dozens.
- **Set in** `exp_output/fundamentals_acceptance/scripts/run_cover.py:95`, **used in** `ACE-Step-1.5/acestep/models/turbo/modeling_acestep_v15_turbo.py:2189`; chosen by the model's authors.
- **Changes:** Accuracy of each step.
- **How to use it:** Keep euler. Heun gave the same song.
- **Too far when:** Twice the work without gain.
- **Evidence:** recall 0.93 against 0.94, SongEval 4.07 against 4.11: Heun against Euler (8 seeds). `docs/research/2026-12-24-ace-sampler-experiments.md:36`

### Scheduler

Which noise levels the steps stop at. *never tried*

- **Our value:** simple: 1.0, 0.955, 0.9, 0.833, 0.75, 0.643, 0.5, 0.3.
- **Elsewhere:** the authors' fixed list, same values.
- **Set in** `exp_output/fundamentals_acceptance/scripts/run_cover.py:96`, **used in** `ACE-Step-1.5/acestep/models/turbo/modeling_acestep_v15_turbo.py:1926`; chosen by the model's authors.
- **Changes:** Must match what turbo learned.
- **How to use it:** Keep simple: it equals the authors' list.
- **Too far when:** Noise or mush.

### Guidance (cfg)

How hard to push toward the text. *authors*

- **Our value:** 1.0 = off.
- **Elsewhere:** ignored by upstream turbo (7.0 for base).
- **Set in** `exp_output/fundamentals_acceptance/scripts/run_cover.py:95`, **used in** `ACE-Step-1.5/acestep/models/turbo/modeling_acestep_v15_turbo.py:1870`; chosen by the model's authors.
- **Changes:** Turbo has guidance baked in.
- **Works together with:** [Negative prompt](#negative-prompt), [Lyric push](#lyric-push).
- **How to use it:** Keep 1.0.
- **Too far when:** Harsh sound, double time.

### End step and leftover noise

Stop early, or keep the last noise. *tested*

- **Our value:** 10000 (run to the end); leftover noise off; add_noise on.
- **Set in** `exp_output/fundamentals_acceptance/scripts/run_cover.py:96`, **used in** `~/w/ComfyUI/nodes.py:1662`; chosen by ComfyUI.
- **Changes:** Would allow two passes with different settings.
- **How to use it:** Used once to switch guides halfway.
- **Too far when:** Hiss if stopped early.
- **Evidence:** 0.784 against 0.806: guide switched mid-way against voice only (8 seeds). `docs/research/2026-12-22-ace-cover-input-math.md:287`

### Attention window

Every second layer looks only near by. *authors*

- **Our value:** 128 positions (about 10 s each way).
- **Set in** `~/w/ComfyUI/comfy/ldm/ace/ace_step15.py:261`, **used in** `~/w/ComfyUI/comfy/ldm/ace/ace_step15.py:227`; chosen by the model's authors.
- **Changes:** Local detail against whole-song form.
- **How to use it:** Fixed.
- **Too far when:** -.

### Number format

How precisely numbers are kept. *tested*

- **Our value:** bf16 in the generator.
- **Set in** `~/w/ComfyUI/comfy/supported_models.py:2403`, **used in** `~/w/ComfyUI/custom_nodes/ace_cover_control/cover_core.py:152`; chosen by ComfyUI.
- **Changes:** Speed and memory.
- **Works together with:** [Codes (group)](#codes-group).
- **How to use it:** Leave; compute code numbers in full precision.
- **Too far when:** Wrong codes, no voice.
- **Evidence:** 1-3 % voiced: before the fix (first takes). `exp_output/ace_cover/report.md:49`

## Latent-to-sound

### Hidden volume guard

After decoding, ComfyUI turns down a song that is too dense and loud (standard deviation over 0.2). *inferred*

- **Our value:** on, threshold 0.2, never turns up.
- **Elsewhere:** upstream has no such step: it divides by the peak if over 1, then peaks at -1 dB.
- **Set in** `~/w/ComfyUI/comfy_extras/nodes_audio.py:109`, **used in** `~/w/ComfyUI/comfy_extras/nodes_audio.py:111`; chosen by ComfyUI.
- **Changes:** Final volume of very loud takes.
- **How to use it:** Compare takes at equal loudness.
- **Too far when:** Loud takes come out quieter than expected.
- **Note:** Did not act on the eight chiA jazz takes: measured here on 2026-12-24, their standard deviation is 0.109-0.140.

### Decoding in pieces

Decode long songs in overlapping tiles to save memory. *never tried*

- **Our value:** not used.
- **Elsewhere:** 512 / 64 in the tiled node.
- **Set in** `~/w/ComfyUI/comfy_extras/nodes_audio.py:187`, **used in** `exp_output/fundamentals_acceptance/scripts/run_cover.py:71`; chosen by ComfyUI.
- **Changes:** Memory only.
- **How to use it:** Only if memory runs out.
- **Too far when:** Clicks at tile joints.

### Latent shift and rescale

Nudge the finished latent before decoding. *never tried*

- **Our value:** not available in our graph (same as 0 and 1).
- **Elsewhere:** 0.0 and 1.0.
- **Set in** `ACE-Step-1.5/acestep/inference.py:141`, **used in** `ACE-Step-1.5/acestep/inference.py:142`; chosen by the model's authors.
- **Changes:** Volume and density of the sound.
- **How to use it:** Upstream offers it against clipping; a two-line node would do.
- **Too far when:** Dull or distorted.

### File format

How the cover is saved. *inferred*

- **Our value:** FLAC, 48 kHz stereo.
- **Set in** `exp_output/fundamentals_acceptance/scripts/run_cover.py:72`, **used in** `~/w/ComfyUI/comfy_extras/nodes_audio.py:203`; chosen by us.
- **Changes:** Nothing audible, unless the peak is over full scale.
- **How to use it:** Check peaks: chiA_s6 touches full scale (measured peak 1.0).
- **Too far when:** Crackle at the loudest moments.

## Final loudness

### Loudness of listening files

All files of a set are set to the same loudness. *inferred*

- **Our value:** -14 LUFS, or lower if one file lacks room.
- **Elsewhere:** blind pairs used -16 LUFS.
- **Set in** `exp_output/pipeline_runs/2026-12-23-jazz/scripts/make_listen.py:9`, **used in** `exp_output/pipeline_runs/2026-12-23-jazz/scripts/make_listen.py:10`; chosen by us.
- **Changes:** Fair listening.
- **How to use it:** Always compare at equal loudness.
- **Too far when:** The louder take wins for the wrong reason.
- **Note:** make_pairs.py uses -16 LUFS, make_listen.py -14.

### Peak limit of listening files

Loudest sample allowed. *inferred*

- **Our value:** -1 dBFS, sample peak, no limiter.
- **Set in** `exp_output/pipeline_runs/2026-12-23-jazz/scripts/make_listen.py:9`, **used in** `exp_output/pipeline_runs/2026-12-23-jazz/scripts/make_listen.py:1`; chosen by us.
- **Changes:** Safety for MP3.
- **How to use it:** Leave.
- **Too far when:** Crackle in MP3.

### Loudness of blind pairs

Same idea for A/B tests. *inferred*

- **Our value:** -16 LUFS, first 40 s, 0.3 s fades.
- **Set in** `exp_output/fundamentals_acceptance/scripts/make_pairs.py:14`, **used in** `exp_output/fundamentals_acceptance/scripts/make_pairs.py:20`; chosen by us.
- **Changes:** Fair A/B.
- **How to use it:** Leave.
- **Too far when:** -.

### MP3 quality

Bit rate. *inferred*

- **Our value:** 320k.
- **Set in** `exp_output/pipeline_runs/2026-12-23-jazz/scripts/make_listen.py:15`, **used in** `exp_output/pipeline_runs/2026-12-23-jazz/scripts/make_listen.py:15`; chosen by us.
- **Changes:** Nothing you can hear.
- **How to use it:** Leave.
- **Too far when:** -.

### Raise the voice after the cover

Split the cover and turn the voice up. *tested*

- **Our value:** not in the pipeline; +4 dB worked once.
- **Set in** `docs/research/2026-12-22-ace-cover-input-math.md:303`; chosen by our tests.
- **Changes:** Words, without losing swing.
- **How to use it:** +4 dB as a last step; +8 is no better.
- **Too far when:** Voice floats on top; separation noise.
- **Evidence:** 0.784 against 0.705: +4 dB against the untouched cover (8 seeds). `docs/research/2026-12-22-ace-cover-input-math.md:303`

## Judges and thresholds

### Word score, English

Share of lyric words a speech recogniser hears. *tested*

- **Our value:** at least 0.70.
- **Set in** `scripts/music_eval/gates.py:14`, **used in** `scripts/music_eval/gates.py:43`; chosen by our tests.
- **Changes:** Which takes are thrown out.
- **How to use it:** Rank by it; do not trust differences under 0.1.
- **Too far when:** Good takes rejected because the recogniser misheard.
- **Evidence:** 0.81 ± 0.08: ACE English takes; a take with a dropped line 0.70 (16 seeds). `exp_output/music_eval/report.md:93`

### Word score, Russian

Same for Russian. *tested*

- **Our value:** at least 0.55 (provisional).
- **Set in** `scripts/music_eval/gates.py:15`, **used in** `scripts/music_eval/gates.py:43`; chosen by our tests.
- **Changes:** Which takes are thrown out.
- **How to use it:** As above. Current songs reach 0.9, so 0.55 no longer filters anything.
- **Too far when:** As above.
- **Evidence:** 0.60-0.74: Russian picks at the time (picks only). `exp_output/music_eval/report.md:94`

### Skipped or repeated lines

Lines missing or sung twice. *tested*

- **Our value:** 0.
- **Set in** `scripts/music_eval/gates.py:16`, **used in** `scripts/music_eval/gates.py:43`; chosen by our tests.
- **Changes:** Which takes are thrown out.
- **How to use it:** Listen before rejecting: hooks get misheard.
- **Too far when:** Recogniser errors counted as losses.
- **Evidence:** caught exactly: songs with lines cut or doubled on purpose (test set). `exp_output/music_eval/report.md:95`

### Melody match (kappa)

How well the sung tune follows the score, 0 chance, 1 perfect. *tested*

- **Our value:** at least 0.50.
- **Set in** `scripts/music_eval/gates.py:18`, **used in** `scripts/music_eval/gates.py:43`; chosen by our tests.
- **Changes:** Which takes are thrown out.
- **Works together with:** [Pitch expression (pexp)](#pitch-expression-pexp).
- **How to use it:** Use note hits next to it.
- **Too far when:** Natural pitch movement and narrow tunes score low.
- **Evidence:** right tune at least 0.67, wrong at most 0.11: right against wrong melody (test set). `exp_output/music_eval/report.md:96`
- **Note:** The jazz, blues and English covers people like score 0.30-0.48 (2026-12-23-chiaki-guide-retest.md), so they fail this gate; the electro guide itself reads only 0.517.

### Gaps and silence (group)

Longest pause in the singing, dead air, silent end, first word, voice present. *tested*

- **Our value:** 8 s, 2 s, 5 s, 15 s, 5 s.
- **Set in** `scripts/music_eval/gates.py:20`, **used in** `scripts/music_eval/gates.py:43`; chosen by our tests.
- **Changes:** Which takes are thrown out.
- **How to use it:** Write a different limit for songs with long band breaks.
- **Too far when:** Songs with real solos rejected.
- **Evidence:** 25.7 s: the gap Kirill rejected; good picks 1.7-3.3 s (3 picks). `exp_output/music_eval/report.md:98`

### Start loudness

The beginning may not be much quieter than the song. *tested*

- **Our value:** at least -4 dB (provisional).
- **Set in** `scripts/music_eval/gates.py:24`, **used in** `scripts/music_eval/gates.py:43`; chosen by our tests.
- **Changes:** Which takes are thrown out.
- **How to use it:** Treat as a hint: 53 of 64 early takes failed it.
- **Too far when:** Good quiet intros fail.
- **Evidence:** -4.9 dB: one take called still weak (1). `exp_output/music_eval/report.md:102`

### Highest register

Voice not too high. *tested*

- **Our value:** 76 (E5), provisional.
- **Set in** `scripts/music_eval/gates.py:25`, **used in** `scripts/music_eval/gates.py:43`; chosen by our tests.
- **Changes:** Which takes are thrown out.
- **How to use it:** Catches octave jumps only.
- **Too far when:** -.
- **Evidence:** 76: octave jumps (test set). `exp_output/music_eval/report.md:103`

### Reverb length (two checks)

How long the voice rings on. *tested*

- **Our value:** 400 ms each.
- **Set in** `scripts/music_eval/gates.py:26`, **used in** `scripts/music_eval/gates.py:43`; chosen by our tests.
- **Changes:** Which takes are thrown out.
- **How to use it:** Fix with the caption or a drier guide.
- **Too far when:** Echoey voice.
- **Evidence:** clean 279, medium 469, heavy 723 ms: added reverb steps (test set). `exp_output/music_eval/report.md:104`

### Metallic ringing

Sharp narrow tones in the voice. *tested*

- **Our value:** 12 dB.
- **Set in** `scripts/music_eval/gates.py:28`, **used in** `scripts/music_eval/gates.py:43`; chosen by our tests.
- **Changes:** Which takes are thrown out.
- **How to use it:** More pitch movement in the guide lowers it.
- **Too far when:** Metallic voice.
- **Evidence:** 13.4 / 19.3 against 8.4 dB: comb-filtered against clean (test set). `exp_output/music_eval/report.md:106`

### Buzz

Too clean harmonics high up, as in synthetic voices. *tested*

- **Our value:** 8 dB (provisional).
- **Set in** `scripts/music_eval/gates.py:29`, **used in** `scripts/music_eval/gates.py:43`; chosen by our tests.
- **Changes:** Which takes are thrown out.
- **How to use it:** Hint only.
- **Too far when:** Synthetic sheen.
- **Evidence:** 8.7-11.3 against 4.6-7.7 dB: synthetic voice against ACE (a few songs). `exp_output/music_eval/report.md:107`
- **Note:** 2026-12-21-ace-k3-production.md shows it fails on 13 of 16 K=2 takes.

### Clicks

Sudden ticks. *tested*

- **Our value:** 3 (provisional).
- **Set in** `scripts/music_eval/gates.py:30`, **used in** `scripts/music_eval/gates.py:43`; chosen by our tests.
- **Changes:** Which takes are thrown out.
- **How to use it:** Hint only.
- **Too far when:** Ticks.
- **Evidence:** 5/5 and 20/20 found: injected clicks (test set). `exp_output/music_eval/report.md:108`
- **Note:** One click over this provisional limit is what kept K=2 as the default.

### Line matching limits (group)

How similar a heard word must be, and when a line counts as skipped, garbled or repeated. *inferred*

- **Our value:** 0.6 / 0.34 / 0.67 / 0.6.
- **Set in** `scripts/music_eval/completeness.py:16`, **used in** `scripts/music_eval/completeness.py:17`; chosen by us.
- **Changes:** Skipped-line counts.
- **How to use it:** Leave.
- **Too far when:** Misheard lines called skipped.

### Speech recognisers

Who listens. *tested*

- **Our value:** GigaAM v4 for Russian, Whisper large-v3 for English.
- **Set in** `scripts/music_eval/asr.py:4`, **used in** `scripts/music_eval/asr.py:80`; chosen by our tests.
- **Changes:** All word scores.
- **How to use it:** Look at both; ask a person about the name.
- **Too far when:** Different recogniser, different ranking.
- **Evidence:** 0.90: agreement with the earlier Whisper study (rank correlation) (not stated). `docs/research/2026-12-21-ace-steered-pipeline.md:78`

### Dropout check

Finds holes inside a take. *tested*

- **Our value:** 34 dB under the loud level for 0.15 s or more; first and last 2 s ignored.
- **Set in** `exp_output/fundamentals_acceptance/diagnosis_recall/dropouts.py:7`, **used in** `exp_output/fundamentals_acceptance/diagnosis_recall/dropouts.py:13`; chosen by our tests.
- **Changes:** Finds copied silence.
- **Works together with:** [Band in the guide](#band-in-the-guide).
- **How to use it:** Run on the guide first, then the takes.
- **Too far when:** Holes between phrases.
- **Evidence:** 85th percentile: after the older median version saw none (3 takes rechecked). `docs/research/2026-12-23-long-vowels-and-barks.md:102`
- **Note:** Not in the harness or the ranking script.

### ACE's own lyric score (group)

Reads ACE's attention to see which lines were sung; run for every cover. *tested*

- **Our value:** flag a line under 0.5 coverage; 8 steps, seed 42.
- **Set in** `exp_output/fundamentals_acceptance/scripts/run_cover.py:101`, **used in** `~/w/ComfyUI/custom_nodes/ace_lyric_coverage/__init__.py:314`; chosen by the model's authors.
- **Changes:** Fast warning of missing lines.
- **How to use it:** Use to pick among many seeds; it misses half of the lost lines.
- **Too far when:** False calm.
- **Evidence:** precision 0.99, recall 0.51: lines flagged against lines skipped (832 lines). `docs/research/2026-12-20-ace-lyric-coverage.md:21`
- **Evidence:** 0.92 against 0.84: picked take against group mean (8 seeds). `docs/research/2026-12-20-ace-lyric-coverage.md:19`

### Name check

Was the product name heard?. *tested*

- **Our value:** both recognisers must hear it.
- **Set in** `exp_output/pipeline_runs/2026-12-23-jazz/scripts/key_words.py:2`; chosen by us.
- **Changes:** Which take wins.
- **How to use it:** Rank on it before the word score, by the recipe.
- **Too far when:** A take without the name wins.
- **Evidence:** 1 of 8: takes with the name heard in jazz v5 (8 seeds). `docs/research/2026-12-23-long-vowels-and-barks.md:107`
- **Note:** Lives in run folders; not in the ranking script.

### Take ranking

The order in which takes are preferred. *inferred*

- **Our value:** no skipped lines, fewest failed gates, kappa over 0.5, fewest provisional failures, note hits, words.
- **Set in** `exp_output/fundamentals_acceptance/scripts/picks.py:27`, **used in** `exp_output/fundamentals_acceptance/scripts/picks.py:28`; chosen by us.
- **Changes:** Which take you hear.
- **How to use it:** Add dropouts and the name; read K from the take file.
- **Too far when:** Best take on paper sounds wrong.
- **Note:** picks.py reads K from the text _k3_ in the name, else says 2: takes named chiA_* ran at K=3 and would be labelled 2. The recipe names a different picks.py (exp_output/ace_ru_cover/scripts/picks.py).

### Taste models

SongEval and audiobox give a beauty mark. *tested*

- **Our value:** reported, never a gate.
- **Set in** `scripts/music_eval/aesthetics.py:3`, **used in** `scripts/music_eval/evaluate.py:4`; chosen by us.
- **Changes:** Nothing automatic.
- **How to use it:** Ignore for decisions.
- **Too far when:** Disagrees with Kirill.
- **Evidence:** disagree: models against Kirill's ratings (two packs of 8). `docs/research/2026-12-21-ace-steered-pipeline.md:81`

## Seeds

### Seed

The number that picks the starting noise, so each seed is another take. *tested*

- **Our value:** 1 to 8 (6 in the example run).
- **Elsewhere:** driver default 1-4.
- **Set in** `exp_output/pipeline_runs/2026-12-23-jazz/scripts/covers_local.sh:6`, **used in** `exp_output/fundamentals_acceptance/scripts/run_cover.py:95`; chosen by us.
- **Changes:** Almost everything you hear differently between takes.
- **Works together with:** [Takes per song](#takes-per-song), [Encoder jitter](#encoder-jitter).
- **How to use it:** Same seeds in both arms of a test.
- **Too far when:** A single seed proves nothing.
- **Evidence:** 0.08-0.20: spread of the word score between seeds (16 seeds). `exp_output/music_eval/report.md:133`
- **Evidence:** 0.62: likeness of two seeds' latents (8 seeds). `docs/number-guide/findings.md:15`

### Takes per song

How many seeds before choosing. *tested*

- **Our value:** 8.
- **Elsewhere:** driver default 4.
- **Set in** `docs/guides/ace-cover-production-recipe.md:18`, **used in** `exp_output/fundamentals_acceptance/scripts/run_cover.py:127`; chosen by us.
- **Changes:** Chance of one very good take.
- **How to use it:** 8; more if the first step could reject bad ones early.
- **Too far when:** Time.
- **Evidence:** 0.92 against 0.84: pick of 8 against the mean (8 seeds). `docs/research/2026-12-20-ace-lyric-coverage.md:19`

### Where the noise is drawn

The starting noise is made on the processor, so it is equal on every machine. *tested*

- **Our value:** CPU.
- **Set in** `~/w/ComfyUI/comfy/sample.py:11`; chosen by ComfyUI.
- **Changes:** Repeats across computers.
- **How to use it:** Compare only takes from the same computer.
- **Too far when:** Same seed, slightly different take.
- **Evidence:** 0.967: same seed on two computers (1 take). `docs/music-backlog.md:30`

### Vibrato seed

Random choices of the vibrato script. *never tried*

- **Our value:** 0.
- **Set in** `exp_output/fundamentals_acceptance/scripts/add_vibrato.py:21`, **used in** `exp_output/fundamentals_acceptance/scripts/add_vibrato.py:25`; chosen by us.
- **Changes:** Tiny.
- **How to use it:** Leave.
- **Too far when:** -.

### Build seed

Random choices of the piano performer. *never tried*

- **Our value:** 0.
- **Set in** `scripts/music_symbolic/build.py:308`, **used in** `scripts/music_symbolic/build.py:245`; chosen by us.
- **Changes:** Nothing for flat-tempo band textures.
- **How to use it:** Leave.
- **Too far when:** -.

## Training/LoRA

### LoRA rank and alpha

Size of the small add-on network, and its volume (alpha divided by rank). *never tried*

- **Our value:** none trained; authors: rank 8, alpha 16.
- **Set in** `ACE-Step-1.5/acestep/training/configs.py:22`, **used in** `ACE-Step-1.5/acestep/training/configs.py:23`; chosen by the model's authors.
- **Changes:** How much it can learn.
- **How to use it:** Our survey suggests 64 / 128 through Side-Step.
- **Too far when:** Too big: copies its songs.
- **Evidence:** 8 directions hold 83 %, 64 hold 97 %: gradient of one lyric matrix (1 song, 1 step). `docs/number-guide/findings.md:103`
- **Evidence:** half strength: ComfyUI loading a file without alpha; read from code. `docs/research/2026-12-21-ace-lora-survey.md:21`
- **Note:** Defaults 8/16 (configs.py) against 64/128 (2026-12-21-ace-lora-survey.md, community trainer).

### Which layers learn

Where the add-on is attached. *never tried*

- **Our value:** authors: query, key, value and output of attention, all layers.
- **Set in** `ACE-Step-1.5/acestep/training/configs.py:26`, **used in** `ACE-Step-1.5/acestep/training_v2/configs.py:37`; chosen by the model's authors.
- **Changes:** Words, voice or style.
- **How to use it:** For words only: cross-attention in layers 2-6 (idea).
- **Too far when:** Whole sound drifts.
- **Evidence:** 10 % of the usual size: layers 2-6 only; an idea. `docs/number-guide/findings.md:46`

### LoRA dropout

Randomly rests parts while learning. *never tried*

- **Our value:** authors: 0.1.
- **Set in** `ACE-Step-1.5/acestep/training/configs.py:24`, **used in** `ACE-Step-1.5/acestep/training/configs.py:35`; chosen by the model's authors.
- **Changes:** Guards against copying.
- **How to use it:** Leave.
- **Too far when:** -.

### LoKr settings (group)

Another add-on type, faster to train. *never tried*

- **Our value:** authors: 64 / 128, rate 0.03, 500 rounds.
- **Set in** `ACE-Step-1.5/acestep/training/configs.py:45`, **used in** `ACE-Step-1.5/docs/en/LoRA_Training_Tutorial.md:316`; chosen by the model's authors.
- **Changes:** Training time.
- **How to use it:** Try if a LoRA takes too long.
- **Too far when:** Unstable.

### Learning rate and warm-up

Size of each learning step. *never tried*

- **Our value:** authors: 0.0001 after 100 warm-up steps, adamw, cosine.
- **Set in** `ACE-Step-1.5/acestep/training/configs.py:106`, **used in** `ACE-Step-1.5/acestep/training_v2/configs.py:126`; chosen by the model's authors.
- **Changes:** Speed and stability.
- **How to use it:** Start here.
- **Too far when:** Loss jumps, noise.

### Rounds over the data

How often each song is seen. *never tried*

- **Our value:** authors: 100 in code; tutorial 800 for 10-20 songs, 500 for about 100.
- **Set in** `ACE-Step-1.5/acestep/training/configs.py:109`, **used in** `ACE-Step-1.5/docs/en/LoRA_Training_Tutorial.md:268`; chosen by the model's authors.
- **Changes:** Too few: nothing; too many: copies.
- **How to use it:** Save every 10 rounds and listen.
- **Too far when:** It sings its training songs.
- **Note:** Code default 100, tutorial 500-800, survey 300-500.

### Batch and accumulation

Songs per step. *never tried*

- **Our value:** authors: 1, summed over 4.
- **Set in** `ACE-Step-1.5/acestep/training/configs.py:107`, **used in** `ACE-Step-1.5/acestep/training/configs.py:108`; chosen by the model's authors.
- **Changes:** Memory.
- **How to use it:** Leave.
- **Too far when:** Out of memory.
- **Evidence:** 9.8 GB: one song forward and back with recomputing (1 run). `docs/number-guide/findings.md:106`

### Which noise levels it trains on

Official trainer: only the 8 turbo levels. Newer trainer: a bell curve. *never tried*

- **Our value:** mean -0.4, spread 1.0.
- **Set in** `ACE-Step-1.5/acestep/training_v2/configs.py:145`, **used in** `ACE-Step-1.5/acestep/training_v2/timestep_sampling.py:26`; chosen by the model's authors.
- **Changes:** Must match how we run.
- **Works together with:** [Noised start K](#noised-start-k).
- **How to use it:** For K=3 only levels up to 0.83 matter (idea).
- **Too far when:** Learns a stage we skip.
- **Note:** Two trainers in one repository sample differently. The survey's advice to use Side-Step rests on this.

### Text dropout

Share of steps that hide the text. *never tried*

- **Our value:** authors: 0.15.
- **Set in** `ACE-Step-1.5/acestep/training_v2/configs.py:142`, **used in** `ACE-Step-1.5/acestep/training_v2/timestep_sampling.py:80`; chosen by the model's authors.
- **Changes:** Needed for guidance only.
- **How to use it:** Turbo runs without guidance; lower may be fine (idea).
- **Too far when:** -.

### Longest training song

Cut length in seconds. *never tried*

- **Our value:** authors: 240.
- **Set in** `ACE-Step-1.5/acestep/training_v2/configs.py:231`; chosen by the model's authors.
- **Changes:** Memory.
- **How to use it:** Our songs are 65 s.
- **Too far when:** -.

### LoRA strength when singing

Volume of the add-on. *never tried*

- **Our value:** no LoRA loaded.
- **Set in** `~/w/ComfyUI/comfy/lora.py:402`; chosen by us.
- **Changes:** Style or voice.
- **How to use it:** Community range 0.2-0.7 for a raspy voice.
- **Too far when:** Flat voice, changed mood.
- **Evidence:** 0.2-0.7: one public LoRA's advice. `docs/research/2026-12-21-ace-lora-survey.md:17`

## Settings we never touch

### DCW correction (group)

After each step, corrects low and high parts of the latent separately. *never tried*

- **Our value:** missing in our graph.
- **Elsewhere:** on for turbo: double, 0.05 low, 0.02 high, haar.
- **Range:** 0-0.1.
- **Set in** `ACE-Step-1.5/acestep/inference.py:159`, **used in** `ACE-Step-1.5/acestep/models/turbo/modeling_acestep_v15_turbo.py:2145`; chosen by the model's authors.
- **Changes:** The authors say general quality.
- **Works together with:** [Steps](#steps), [Sampler](#sampler).
- **How to use it:** Write a sampler wrapper; one 8-seed test.
- **Too far when:** Over 0.1: distortion.
- **Note:** Upstream turns it on for turbo by default; ComfyUI has no such code, so we run without an author default.

### Heun

A second look in each step. *tested*

- **Our value:** euler.
- **Elsewhere:** euler.
- **Set in** `ACE-Step-1.5/acestep/inference.py:153`, **used in** `ACE-Step-1.5/acestep/models/turbo/modeling_acestep_v15_turbo.py:2073`; chosen by the model's authors.
- **Changes:** Cleaner path in few steps.
- **Works together with:** [Sampler](#sampler).
- **How to use it:** Tried on 2026-12-24: the same song for twice the work. Keep euler.
- **Too far when:** Twice the time.

### Random steps (sde)

Adds fresh noise after each step. *never tried*

- **Our value:** ode.
- **Elsewhere:** ode.
- **Set in** `ACE-Step-1.5/acestep/inference.py:152`, **used in** `ACE-Step-1.5/acestep/models/turbo/modeling_acestep_v15_turbo.py:2150`; chosen by the model's authors.
- **Changes:** Variety, sometimes texture.
- **How to use it:** Last on the list: it would break the hold of the guide.
- **Too far when:** Loses the guide.

### Own step list

Choose the noise levels yourself. *never tried*

- **Our value:** none.
- **Elsewhere:** none.
- **Set in** `ACE-Step-1.5/acestep/inference.py:170`, **used in** `ACE-Step-1.5/acestep/models/turbo/modeling_acestep_v15_turbo.py:1917`; chosen by the model's authors.
- **Changes:** More steps where words are settled.
- **Works together with:** [Steps](#steps), [Shift](#shift), [Noised start K](#noised-start-k).
- **How to use it:** Add steps between 0.83 and 0.5; upstream snaps to 20 allowed values.
- **Too far when:** Off the levels it learned.

### Speed limit and smoothing (group)

Caps or smooths each step's change. *never tried*

- **Our value:** missing in our graph.
- **Elsewhere:** 0 and 0; authors hint at 2.0 and 0.1.
- **Set in** `ACE-Step-1.5/acestep/inference.py:154`, **used in** `ACE-Step-1.5/acestep/models/turbo/modeling_acestep_v15_turbo.py:2075`; chosen by the model's authors.
- **Changes:** Harsh moments, ringing.
- **How to use it:** Small sampler wrapper; test 2.0 and 0.1 alone.
- **Too far when:** Dull sound.

### Retake variation

Mix a second noise into the first: a cousin of a good take. *never tried*

- **Our value:** missing in our graph.
- **Elsewhere:** 0.
- **Set in** `ACE-Step-1.5/acestep/inference.py:182`, **used in** `ACE-Step-1.5/acestep/models/turbo/modeling_acestep_v15_turbo.py:1866`; chosen by the model's authors.
- **Changes:** Small changes to a take you like.
- **Works together with:** [Seed](#seed).
- **How to use it:** Mix two noises before the sampler.
- **Too far when:** Becomes another take.

### Repaint (group)

Sing one stretch again and keep the rest. *never tried*

- **Our value:** missing in our graph.
- **Elsewhere:** off; balanced, strength 0.5, blend 10 frames.
- **Set in** `ACE-Step-1.5/acestep/inference.py:172`, **used in** `ACE-Step-1.5/acestep/inference.py:177`; chosen by the model's authors.
- **Changes:** Fix one lost line or the name.
- **Works together with:** [Chunk mask](#chunk-mask).
- **How to use it:** Needs a mask in our node.
- **Too far when:** Audible joints.

### Flow edit (group)

Changes a finished song's words or style while keeping the rest. *never tried*

- **Our value:** missing in our graph.
- **Elsewhere:** off.
- **Set in** `ACE-Step-1.5/acestep/inference.py:193`, **used in** `ACE-Step-1.5/acestep/inference.py:198`; chosen by the model's authors.
- **Changes:** Word fixes.
- **How to use it:** After repaint.
- **Too far when:** Muddy result.

### Lyric push

Make ACE listen harder to the words: raise word attention, or guide on lyrics only. *never tried*

- **Our value:** missing in our graph.
- **Elsewhere:** does not exist upstream.
- **Range:** gain 1.2-2; guidance 1.5-3 (our guesses).
- **Set in** `docs/music-backlog.md:47`; chosen by the model's authors.
- **Changes:** Lost words.
- **Works together with:** [Guidance (cfg)](#guidance-cfg), [Which layers learn](#which-layers-learn).
- **How to use it:** Raise it in the seven reading heads only (layers 2-6).
- **Too far when:** Shouted or repeated words.
- **Evidence:** 76 %: attention of the best head on the sung word (1 take). `docs/number-guide/findings.md:28`

### Author's final volume and fades

Peak set to -1 dB, optional fades. *never tried*

- **Our value:** missing in our graph.
- **Elsewhere:** on, -1 dB.
- **Set in** `ACE-Step-1.5/acestep/inference.py:136`, **used in** `ACE-Step-1.5/acestep/audio_utils.py:72`; chosen by the model's authors.
- **Changes:** Peaks; chiA_s6 has a peak of 1.0.
- **Works together with:** [Hidden volume guard](#hidden-volume-guard).
- **How to use it:** Leave headroom before saving FLAC.
- **Too far when:** -.

## Settings that do nothing here

### Free tempo

Slowing down at line ends and inside phrases. *never tried*

- **Why it does nothing:** The rubato constants do nothing in covers because the tempo is flat.
- **Our value:** off: guides are built with --tempo flat; the built-in curve (at most 8 % inside, 7 % line end, 30 % final) is unused.
- **Elsewhere:** build.py default: phrase.
- **Set in** `exp_output/pipeline_runs/2026-12-23-jazz/scripts/build_voice.sh:10`, **used in** `scripts/music_symbolic/tempo.py:19`; chosen by us.
- **Changes:** Whether the song breathes or runs like a clock.
- **How to use it:** Keep flat: the cover driver sends one bpm.
- **Too far when:** Swing and drum timing fall apart.

### Vowel and consonant length controls (group)

Sing unstressed vowels fully; lengthen consonants; keep at least 55 % and 70 ms of a vowel. *inferred*

- **Why it does nothing:** Off in every current voice config, so VOWEL_KEEP and VOWEL_MIN_MS do nothing.
- **Our value:** both off (false, 0 ms).
- **Set in** `scripts/music_symbolic/voice.py:32`, **used in** `scripts/music_symbolic/voice.py:18`; chosen by us.
- **Changes:** Diction of the guide.
- **How to use it:** Try consonant_min_ms if consonants get lost in chains.
- **Too far when:** Over-pronounced, choppy.

### Mix of the symbolic build (group)

Voice 8 LU over piano, voice EQ, compressor 2.5:1, bus compressor 1.5:1, piano timing shift 27 ms. *tested*

- **Why it does nothing:** Does not reach the cover: the guide takes the dry voice and the piano stem.
- **Our value:** 8 LU / 2.5:1 / 1.5:1 / 27 ms.
- **Set in** `scripts/music_symbolic/stages_audio.py:18`, **used in** `scripts/music_symbolic/stages_audio.py:264`; chosen by us.
- **Changes:** Only the preview song, not the ACE cover.
- **How to use it:** Ignore for covers.
- **Too far when:** -.
- **Evidence:** 0.35 to 0.23: 8 LU with three other changes (1 song). `docs/research/2026-12-21-ace-steered-pipeline.md:65`

### Cover source

Feed ACE the codes, or the guide's raw latent. *never tried*

- **Why it does nothing:** --source raw is not supported by the current node.
- **Our value:** codes (fsq).
- **Elsewhere:** fsq.
- **Range:** fsq, raw.
- **Set in** `exp_output/fundamentals_acceptance/scripts/run_cover.py:124`, **used in** `~/w/ComfyUI/custom_nodes/ace_cover_control/cover_core.py:167`; chosen by the model's authors.
- **Changes:** How much of the guide's sound comes through.
- **How to use it:** Do not pass raw: our node has no such input and the run fails. Upstream calls it cover-nofsq.
- **Too far when:** The cover would sound like the guide.
- **Evidence:** untried: backlog note. `docs/music-backlog.md:134`

### Length rule for plain ACE

Bars of singing plus 8 s in front and 6 s behind. *tested*

- **Why it does nothing:** Not used in covers.
- **Our value:** 2 bars a line, 1 for short lines, 8 s + 6 s.
- **Set in** `exp_output/final_v3/scripts/ace_common.py:73`, **used in** `exp_output/final_v3/scripts/ace_common.py:77`; chosen by our tests.
- **Changes:** Only songs made without a guide.
- **How to use it:** Not used in covers.
- **Too far when:** -.
- **Evidence:** 72 s: duration sweep (16 songs per language). `docs/research/2026-12-21-ace-steered-pipeline.md:46`

### Part of the voice reference

Which 30 s of the reference is used. *never tried*

- **Why it does nothing:** No effect while timbre_ref is none.
- **Our value:** 3x10s.
- **Elsewhere:** upstream takes the three pieces at random places.
- **Range:** 3x10s, first_30s, full.
- **Set in** `exp_output/fundamentals_acceptance/scripts/run_cover.py:76`, **used in** `~/w/ComfyUI/custom_nodes/ace_cover_control/cover_core.py:40`; chosen by the model's authors.
- **Changes:** Nothing now.
- **How to use it:** Only with a reference.
- **Too far when:** -.

### Planner dials (group)

Guidance 2.0, temperature 0.85, top-p 0.9, top-k 0, min-p 0, and this node's seed. *authors*

- **Why it does nothing:** In covers the planner never runs, so all five dials and the node's seed do nothing.
- **Our value:** 2.0 / 0.85 / 0.9 / 0 / 0.
- **Elsewhere:** same.
- **Set in** `exp_output/fundamentals_acceptance/scripts/run_cover.py:68`, **used in** `~/w/ComfyUI/comfy/text_encoders/ace15.py:160`; chosen by the model's authors.
- **Changes:** Only plain ACE songs.
- **How to use it:** Ignore in covers.
- **Too far when:** -.

### Shift

Moves the steps toward the noisy end, where the layout is decided. *never tried*

- **Why it does nothing:** Our node sets the value the model already has (supported_models.py, ACEStep15, shift 3.0), so removing it changes nothing.
- **Our value:** 3.0.
- **Elsewhere:** ComfyUI model default 3.0; this node's own default 1.73; upstream GenerationParams 1.0 with advice to set 3.0.
- **Range:** 1, 2, 3.
- **Set in** `exp_output/final_v3/scripts/run_ace.py:30`, **used in** `~/w/ComfyUI/comfy_extras/nodes_model_advanced.py:163`; chosen by the model's authors.
- **Changes:** Where the 8 steps fall, and so what K means.
- **Works together with:** [Steps](#steps), [Noised start K](#noised-start-k).
- **How to use it:** Leave. Upstream turbo accepts 1, 2 and 3.
- **Too far when:** Bad layout or rough sound.

### Negative prompt

What to steer away from. *authors*

- **Why it does nothing:** Not used at cfg 1.0.
- **Our value:** zeros.
- **Set in** `exp_output/fundamentals_acceptance/scripts/run_cover.py:69`, **used in** `exp_output/fundamentals_acceptance/scripts/run_cover.py:94`; chosen by ComfyUI.
- **Changes:** Nothing.
- **How to use it:** Ignore.
- **Too far when:** -.

### Empty latent

A blank canvas node. *authors*

- **Why it does nothing:** Not connected when K is above 0.
- **Our value:** in the graph, not connected.
- **Set in** `exp_output/fundamentals_acceptance/scripts/run_cover.py:86`, **used in** `~/w/ComfyUI/comfy_extras/nodes_ace.py:72`; chosen by us.
- **Changes:** Only K=0 or plain songs.
- **How to use it:** Ignore.
- **Too far when:** -.

### Master of the symbolic build

Loudness and limiter of our own synthetic song. *inferred*

- **Why it does nothing:** Does not touch ACE covers. Covers have no mastering step at all: no EQ, compressor or limiter.
- **Our value:** -14 LUFS, -1 dBTP.
- **Set in** `scripts/music_symbolic/stages_audio.py:343`, **used in** `scripts/music_symbolic/stages_audio.py:343`; chosen by us.
- **Changes:** Not the cover.
- **How to use it:** Ignore for covers.
- **Too far when:** -.

### Guidance details (group)

When guidance is on, and its variant ADG. *never tried*

- **Why it does nothing:** No effect without guidance.
- **Our value:** missing in our graph.
- **Elsewhere:** 0 to 1, off.
- **Set in** `ACE-Step-1.5/acestep/inference.py:149`, **used in** `ACE-Step-1.5/acestep/inference.py:148`; chosen by the model's authors.
- **Changes:** Nothing on turbo.
- **How to use it:** Skip unless we move to the sft or base model.
- **Too far when:** -.

### Planner extras (group)

Thinking, checks on format, own negative text. *never tried*

- **Why it does nothing:** Upstream skips the planner for covers too.
- **Our value:** missing in our graph.
- **Elsewhere:** on.
- **Set in** `ACE-Step-1.5/acestep/inference.py:203`, **used in** `ACE-Step-1.5/acestep/inference.py:213`; chosen by the model's authors.
- **Changes:** Plain ACE only.
- **How to use it:** Ignore in covers.
- **Too far when:** -.

### Hidden negative inputs (group)

ComfyUI's text encoder accepts negative words the node never offers. *never tried*

- **Why it does nothing:** Planner only.
- **Our value:** missing in our graph.
- **Elsewhere:** not shown.
- **Set in** `~/w/ComfyUI/comfy/text_encoders/ace15.py:227`, **used in** `~/w/ComfyUI/comfy/text_encoders/ace15.py:251`; chosen by the model's authors.
- **Changes:** Plain ACE only.
- **How to use it:** Ignore in covers.
- **Too far when:** -.
