---
status: live
topic: music-generation
---

# Prior art: an interactive music-theory playground on a whole composition

Scope and idea: `2026-12-22-music-theory-playground-idea.md`. Scan done 2026-12-22 with web search plus saved pages
(`docs/research/sources/2026-12-22-theory-playground/`, git-ignored raw/text, tracked cards and fetch log).
Evidence quality: most vendor facts come from vendor pages or search snippets; I did not use the products. Items
marked "unverified" rest on one weak source. Reddit was fetched (HTTP 200) but gave nothing usable.

## Interactive theory teaching tools

| Tool | What the learner controls | Whole song? | Explains | Audio | Sung | Price / state |
|---|---|---|---|---|---|---|
| Ableton Learning Music (https://learningmusic.ableton.com/) | Browser lessons: beats, notes and scales, chords (1-5-6-4), basslines, melodies, song structure, then a free "playground"; famous-song examples ("We Will Rock You", "Get Up, Stand Up") | Short loops and a structure chapter; not a full pipeline | Yes, written lessons next to each widget | Yes, synth | No | Free; 2017, site still up |
| Ableton Learning Synths (https://www.ableton.com/en/blog/new-in-learning-synths-export-to-live-record-your-creations-and-more/) | Synth parameters, with playground; later record and export to Live | No (sound design) | Yes | Yes | No | Free; 2019, updated since |
| Hooktheory Hookpad 3 + TheoryTab + Books + Chord Crush (https://www.hooktheory.com/pricing) | Lead-sheet editor: chords, up to four melody voices, lyrics, band templates (500+ instruments), MIDI/MP3 export; a database of 50k-80k analysed songs; two textbooks (Book I: scales, chord function, tension and release; Book II: sevenths, secondary chords, modes) | Yes at lead-sheet level: whole song, chords plus melody, rendered by a band | Books and "chord-aware" colour coding teach; the editor does not explain your choices | Yes, MIDI band | No | Free tier; paid from about $7-8/month or about $199 lifetime; Aria add-on about $15/month per search snippet (unverified); alive (Hookpad 3) |
| musictheory.net (https://www.musictheory.net/) | Lessons, exercises, small calculators | No | Yes | Short | No | Free; old, alive |
| Chrome Music Lab (https://musiclab.chromeexperiments.com/) | Toy experiments (rhythm, melody, spectrogram) | No | Little | Yes | No | Free; alive |
| Beat Kitchen Harmony Wheel (https://beatkitchen.io/harmony/) | Wheel of keys; MIDI keyboard gives functional analysis; tonic/predominant/dominant colouring; borrowed chords | Chord level only | Labels the function of what you play | Yes | No | Free web tool plus paid plugin/app; alive |
| Harmonic Touch (https://www.scitepress.org/Papers/2019/77004/77004.pdf) | Web practice of scales, chords, inversions, progressions | No | Yes | Yes | No | Academic 2019 |
| teoria.com, open textbooks (Musician's Guide etc.) | Exercises; static examples | No | Yes (text) | Mostly none | No | Free; teoria fetched OK, not studied |
| Yousician / Moises / BandLab for Education | Play-along, stems, class DAW | Real recordings, not generated | Chords and tempo shown; Yousician has an "AI teacher" chat per its store listing | Yes | Real voices only | Subscriptions; alive. Marketing-grade sources (Soundverse, Taskade roundups); not checked first-hand |

Not reached or not studied: Soundtrap, Synthesia, Musician's Guide interactive examples, Theory aQWERTYon, ToneGym circle
of fifths (only seen as search hits).

## AI-assisted composition and "explain the music" tools

| Tool | Control granularity | Explains | Intermediates | Sung | Price / state |
|---|---|---|---|---|---|
| Hookpad Aria (https://arxiv.org/abs/2502.08122) | Infill, continue, melody-from-harmony and reverse, anywhere in a lead sheet; 318k suggestions, 74k accepted from 3k users since March 2024 | No | Lead-sheet editable | No | Free 10/day, paid add-on; Anticipatory Music Transformer fine-tuned on TheoryTab |
| Scaler 3 (https://www.pluginboutique.com/products/14563-Scaler-3, https://scalerplugin.com/) | Chord suggestion by key, voice-leading, modulation (modal interchange, mediants, Neo-Riemannian) inside a DAW | Names scales and relations; no pedagogy found | MIDI | No | About $99; alive (3.4 update) |
| Captain Plugins, Orb Producer Suite, ChordChord, LANDR Producer Suite (https://landr.com/plugins/producer-suite-3) | Chord, melody, bass generators with colour, rhythm, voicing knobs | No | MIDI | No | $29-99 class; Orb about 99 EUR; sources disagree on prices (unverified) |
| Suno Studio 2.0 (https://suno.com/blog/studio-2) | Whole-song generation; since Aug 2026 MIDI clips on a timeline usable as prompt, stem split, chat bar | No theory teaching (chat "understands production") | Stems, MIDI | Yes, generated | Paid tiers; alive. This is the nearest "final song from symbols" path |
| Udio | Inpainting and stems claimed | Unknown | Unknown | Yes | Only a weak source seen (unverified) |
| AIVA | Not found in this scan | | | | |
| LLM tutors: Chat Melody (https://arxiv.org/abs/2504.00636), Pond and Fujinaga (https://arxiv.org/abs/2503.22853) | Chat, score view with MIDI playback; the second paper only tests LLM theory skill | Yes | Playback only | No | Research. Chat Melody: 28 students, higher post-test scores and lower load than self-study (workshop paper). Best LLM theory score 75 percent on exam questions, so LLM explanations need grounding |

## Research prototypes

- ComposeOn / ComposeOn Academy (https://arxiv.org/abs/2502.15255, 2025, CHI-format): the closest academic match. A
  melody the user supplies (voice to MIDI) is extended into a full composition by theory rules, explained at beginner,
  intermediate and advanced levels, with simple editing. N=10 study against Suno: more accessible and enjoyable for
  novices, better for personal expression and learning; users found pure generative music incoherent and impersonal.
  Instrumental, tiny study, no ear-contrast design visible.
- Cococo (CHI 2020, Louie et al., https://magenta.tensorflow.org/people-first-hci-ml-collaborations): novices steering
  Coconet four-part harmony with voice limits and nudges; more control and ownership. Not a teaching tool. (A 2025 CHI
  paper that search results blurred with it, arXiv 2502.09055, is a different co-design of a musical variation system.)
- Lumanote (NIME 2018, https://zenodo.org/records/1302557/files/nime2018_paper0048.pdf): real-time chord and note
  suggestions from theory in a composition aid. Old.
- The Shape of Surprise (https://arxiv.org/abs/2509.25028): review of how AI music tools constrain randomness; relevant
  to our "ACE varies across seeds" problem.
- No explorable-explanation project covering a whole sung composition was found.

## What teaching research says (brief)

- Schwartz and Bransford 1998, "A time for telling" (https://www.wright.edu/sites/www.wright.edu/files/uploads/2017/Feb/event/Schwartz_Bransford_1998_TimeForTelling.pdf):
  analysing contrasting cases first gives learners the differentiated knowledge that makes a later explanation land. This
  supports "hear A and B first, then read why". The experiments were in psychology, not music.
- Variation theory (Marton): learning needs the one feature to vary against a constant background. Only indirect
  sources found; this matches our one-factor, seed-matched A/B.
- Ear-training pedagogy treats contrast as a trainable listening habit (https://uen.pressbooks.pub/auralskills/chapter/contrast/),
  but I found no controlled study of "change one decision in a whole song" for harmony or syncopation. Evidence is thin
  here: the principle is supported, the exact format untested.

## Gap table

| Feature of our idea | Best existing | Gap |
|---|---|---|
| Whole composition as the object of study | Hookpad (lead sheet), ComposeOn (melody to song) | Neither covers the full chain form, key, chords, melody, feel, texture, guide, final song |
| Every stage a logged, explained decision | ComposeOn (levels of explanation) | Hookpad, Scaler, Suno do not explain choices |
| Learner overrules any stage; system reports what breaks | Hookpad (free editing, no check), Scaler (suggest only) | No tool says "this move puts a stress on a weak beat / breaks the cadence" |
| One-factor A/B with everything else held (syncopation, V7 vs IV) | Ableton Learning Music (small loops) | Not on a full arranged song, not seed-matched |
| Every intermediate renderable (lead sheet, MIDI, piano, guide, final) | Hookpad MIDI/MP3, Suno Studio stems/MIDI | No tool exposes the whole ladder |
| Sung final song from the learner's own score | Suno Studio (MIDI as prompt) | Generated singing, no theory layer, no controlled A/B; ACE hear-the-change fidelity is our own open problem |
| Aimed at a non-musician with no prior theory | Ableton Learning Music | Stops short of full songs and sung output |

## Closest competitors

1. Hooktheory Hookpad plus books: whole-song lead sheet, band render, theory teaching in books; no explanation of your choices, no sung output.
2. ComposeOn Academy: explained, theory-based melody-to-composition for novices; small research prototype, no singing, no A/B design.
3. Ableton Learning Music: best "change one thing, hear it" pedagogy for beginners; short loops only.
Runner-up as final-song path: Suno Studio 2.0 (MIDI-as-prompt), but no teaching.

## Risks and lessons for our design

- Contrast has to survive the audio model. Our own notes say ACE varies per seed and changes many things at once, so the
  pure A/B lives at symbolic and guide layers; ACE is "now hear it as a song". Otherwise a learner hears noise, not the
  dominant chord. Check the syncopation and V7 cases at the piano and guide layers first.
- Explanations must be grounded. LLMs scored 75 percent at best on exam-level theory questions (Pond and Fujinaga);
  generate explanations from our pipeline logs and music21 analysis, with the LLM only phrasing them.
- Competitors win on small steps, not on completeness. Ableton Learning Music is loved for short, playable lessons; a
  nine-stage pipeline may overwhelm a novice. Offer a one-concept entry (change one stage, keep the rest) before the
  full ladder.
- Novices in ComposeOn disliked incoherent generated music, and Cococo found control and ownership drive satisfaction.
  Let the learner own the melody or one decision, not just press play.
- Evidence of learning gain is thin: Chat Melody (N=28) and ComposeOn (N=10) are small, workshop-grade. Plan our own
  before/after listening test rather than assuming gains.
- Market note: Hooktheory sells a similar education stack at low prices, and Suno owns the "full song" end; the defensible
  position is the explained, overrulable, whole-pipeline contrast, not generation itself.
