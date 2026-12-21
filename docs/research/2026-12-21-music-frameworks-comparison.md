---
status: live
topic: music-generation
---

# Our composer against existing music frameworks: what they model, what we missed, what to adopt

Kirill, 2026-12-21: "Again compare our ideas with other existing musical frameworks. We are going over basic stuff:
strange that 1. we missed those, 2. others don't have those. And if they do, what else did we miss?" Then, after the
fundamentals audit (`2026-12-21-composer-fundamentals-audit.md`) proposed 15 slices and about 33 days: "We need to
find some (hopefully active) foundational project for this … this is just group math with weird names", "If a good
fit, let's do algebra", "I am not a musician … but I do understand algebra", and "If music21 has everything we need,
then why are we not using all of it?"

Evidence: sources in `sources/2026-12-21-music-frameworks/` (cards and fetch log committed; failed fetches logged),
plus the saved sources of the earlier symbolic-music, jazz-style, composer-fundamentals and lyric-melody surveys. Four
CPU probes in `exp_output/music_frameworks/probes/` (music21 10.5.2, throwaway uv env). Claims from sources we could
not fetch are marked *(not fetched)*.

## Answers in brief

- **Do others have these fundamentals?** Yes, all of them, and for decades. Theory (chromatic Roman numerals, modes,
  meters with beat groupings, tuplets, pickups, key finding, voice leading) is in **music21** (BSD-3, active, pushed
  the day before this doc); it passes 28 of 29 of the audit's failing cases (p1). Style, groove, feel and
  accompaniment are hand-authored style data in **Band-in-a-Box, iReal Pro, MMA and Impro-Visor**. What nobody
  offers is the join we need: a lyric-first composer whose checks connect syllable stress to a style's beat weights
  across meters, for Russian and English.
- **Why did we miss them?** The 2026-12-20 v2 design said to use music21 for the theory; the scorer and the staged
  composer, built the same day under time pressure around one song, hand-rolled a chord parser, function-from-root,
  beat weights and two scale tables instead, and no review compared the code with the design. Our prior-art passes
  looked at melody grading and lyric-to-melody models, never at theory libraries; validators were written as
  constraints for one common-practice 4/4 ballad; the LLM was trusted for vocabulary, so chord symbols were parsed
  but never analysed. Process gap and fix in *Why we missed them*.
- **What else did we miss?** Twelve more items that the frameworks treat as basic, listed in *What else we missed*:
  voice leading between chords, inversions and bass motion, non-chord-tone types, harmonic rhythm, hypermeter, phrase
  types, tension curves, chord-scale theory, pitch spelling, round-trip analysis of our own output, motif operations,
  registers.
- **Recommendation:** use music21 for all theory and notation I/O; write our own code only for what it does not do
  (context rules, style data, syncopation tolerance, accompaniment, feel, text setting, LLM briefs). Use algebra as
  the specification and test language (a glossary from device names to algebra, and property tests stated
  algebraically against music21), not as a second implementation. Four build slices, about 12 days, then 3 days of
  acceptance songs, against the audit's 33.

## Master table: who models each fundamental, and how

Columns: **m21** music21 (probe p1 unless marked); **Tonal** tonal.js; **Acc. engines** Band-in-a-Box, iReal Pro,
MMA, Impro-Visor; **DAW tools** Hookpad, Scaler, Captain Chords, Ableton 12 MIDI tools, Logic Session Players;
**Formal models** GTTM, Melisma, CHORAL, Steedman, Rohrmeier, HarmTrace, EMI; **ML** Magenta, Anticipatory MT,
FIGARO, Composer's Assistant 2, MuseCoco, ChatMusician; **L2M** TeleMelody, ReLyMe, ROC, SongMASS; **Us** today.

| Fundamental | m21 | Tonal | Acc. engines | DAW tools | Formal models | ML | L2M | Us |
|---|---|---|---|---|---|---|---|---|
| Chord function by Roman numeral, applied chords, mixture, N6, aug6 | yes: `RomanNumeral('V7/V')` with target key; `romanNumeralFromChord` gives V/vi, bVI, bII6, Ger65, Picardy I = T (p1) | key tables: `secondaryDominants`, `substituteDominants`, `chordsHarmonicFunction` | Impro-Visor roadmap: implied keys and idiomatic "bricks" | Hookpad scale-degree chords with inversion, applied (`5/6` = V/vi), borrowed (`b7`) | Steedman and Rohrmeier grammars, HarmTrace (Haskell, GPL-3, last upload 2017) | none expose it | TeleMelody: chord + cadence tokens in C/Am | root interval only |
| Cadences and phrase endings | harmonic-function labels (T/S/D); no cadence finder | no | style endings | no | GTTM cadential retention; CHORAL rules *(not fetched)* | no | TeleMelody: punctuation to half/authentic cadence | last two symbols |
| Chromatic melody rules (resolutions) | `voiceLeading.VoiceLeadingQuartet`: parallels, hidden, outward motion, proper resolution | no | Impro-Visor note colouring vs chord and scale | Hookpad flags out-of-key notes *(not fetched)* | CHORAL hundreds of rules *(not fetched)* | learned | no | G3 in-key share fails chromatic melodies |
| Scales and modes | `key.Key('F','dorian')`, all seven modes, harmonic/melodic minor, `WeightedHexatonicBlues`; pentatonic via `ConcreteScale` | `Mode`, `Scale`, `Pcset` (12-bit chroma), `chordScales` per key | per style | Hookpad mode selector; Captain key + scale | Tymoczko, diatonic set theory (maximal evenness) | MuseCoco key attribute (paper) | major/minor only | major/minor |
| Meters with beat groupings (5/4 = 3+2, 7/8 = 2+2+3) | `TimeSignature('3+2/4')` beat strength 1, ¼, ¼, ½, ¼; `2+2+3/8` likewise (p1) | `TimeSignature` incl. additive | iReal Afro 12/8 style; BiaB triple and compound styles *(not fetched)* | DAWs: any signature | GTTM metrical preference rules; Melisma meter *(not fetched)* | MuseCoco time-signature attribute (paper) | 4/4 (TeleMelody bar/beat tokens) | 2/4…12/8 planned, renderer 4/4 |
| Syncopation and anticipations | beat strength per note; no syncopation measure | `RhythmPattern` (euclid, rotate) | style patterns with pushes | Ableton Euclidean, Captain rhythms | Longuet-Higgins & Lee measure *(not fetched)*; Witek 2014 (saved) | CA2 rhythmic conditioning and "rhythmic interest" | ReLyMe strong/weak beat rule | one push rule in one style |
| Triplets, tuplets, pickups | `duration.Tuplet`, exact fractions; pickup via `paddingLeft` (beat 4, p1) | `DurationValue` | yes | yes | n/a | tokens | no | 32nd grid, no pickups |
| Swing and feel | none (MIDI writer plays straight) | no | core feature: swing per style, Impro-Visor melody/comp swing, MMA `SwingMode` skew | Logic swing, Session Players | no | GrooveVAE microtiming | no | experiment script |
| Accompaniment patterns and texture | none | `Voicing` with voice leading | core: style files, RealTracks, walking bass, comping | Session Players follow chords; Ableton Arpeggiate/Strum | no | AMT and CA2 infill per track | no | two textures |
| Form | `romanText` sections; no templates | no | chorus forms, intro/ending per style | Hookpad sections | GTTM grouping; Steedman 12-bar grammar | Music Transformer repetition (learned) | ROC same rhythm, same melody | lines and groups |
| Modulation and tonicisation | windowed Krumhansl key: C, D(misread), G (p1) | no | Impro-Visor roadmap keys | no | Rohrmeier tonicisation rules | no | no | one key |
| Motif development | `search`, transposition/inversion of streams | `Collection` ops | no | Scaler motion patterns *(vendor page thin)* | EMI recombination with "signatures" | Music Transformer | ROC, SongMASS | groups only |
| Dynamics and articulation | full data model (`dynamics`, `articulations`, `expressions`) | no | velocities per style | velocity tools | no | Performance RNN, Pianist Transformer | no | none |
| Text setting | lyrics data model | no | no | no | no | ChatMusician ABC lyrics | stress, rests, structure rewards (4/4, EN/ZH) | RU/EN stress rules |
| Quarter-tones | `Pitch('C~4')`, `microtone=50` → 60.5 (p2) | no | no | no | Wyschnegradsky tables (our own research) | PerFormer | no | out of scope |

So the answer to "others don't have those" is the reverse: every row has a mature model somewhere. Theory rows are
covered by one BSD library; performance rows by commercial or GPL accompaniment engines; text setting by research
code that stops at 4/4 and English/Chinese.

## Is music21 everything we need? (probes p1, p3)

**Coverage of the audit's failing cases (p1, 28/29 pass):** V7/V parses with target key G; `romanNumeralFromChord`
labels E-G#-B as V/vi, Ab-C-Eb as bVI, F-Ab-Db as bII6, Ab-C-Eb-F# as Ger65 (and `isGermanAugmentedSixth`), C major
in C minor as I with tonic function (Picardy), D#°7 in C as #iiø7, Db7 as bII7; `G7b9`, `Cm7b5`, `F7#11` chord
symbols; `F dorian` key whose IV is Bb major; all seven modes; harmonic/melodic minor and a hexatonic blues scale;
a blues lick 100 % in a blues collection (60 % in C major); a Dorian vamp 100 % in F dorian; 5/4 as 3+2 and 7/8 as
2+2+3 with the right secondary strong beats; 6/8 compound; quarter-note triplets; a pickup bar; outer-voice
fifths in German sixth to V detected; outward contrary resolution read. The one fail: by default D7 in C is labelled
II7; `preferSecondaryDominants=True` gives V7/V.

**Not context-aware (p3).** The Roman-numeral labeller looks at one chord in one key:
- With the secondary preference on, it over-labels: in the approved draft (c minor) every Eb is "V/VI" although it
  goes to Cm, and in two Bb-major drafts the tonic Bb is "V/IV". Off, every applied chord is a chromatic degree
  (II7). Either way the target must be confirmed by the next chord: our layer, about 30 lines.
- It is spelling-sensitive and its key finder returns the enharmonic it prefers: a D#-minor draft came back as Eb
  minor, and its sharp-spelled chords got figures like `#vii` and `##iø65b3`. Validators must use the declared key
  from the spec, not `analyze('key')`.
- Windowed key finding read the pivot region of a C→G modulation as D major; tonicisation vs modulation needs a
  cadence-confirmed rule (ours).
- Cadence detection, phrase types and harmonic rhythm are not there.

**Costs on CPU (p3, eight rated drafts):** import 1.25 s once; MusicXML parse 0.01–0.40 s; key, Roman numerals for
every chord, beat strength for every note and an outer-voice parallel check 0.11–0.44 s per draft. Fine for
validators that run once per draft or per stage; for inner loops, convert once per draft and keep music21 objects.

**Outside music21's scope**, whatever we do: generating songs (the LLM stages), the style data (which devices a
style uses, its cadence policy, syncopation tolerance, density, form), a syncopation measure, accompaniment
patterns, swing and feel at render time, text setting rules and the LLM briefs and handbook.

## Algebraic core: examined seriously (probe p2)

Kirill reads algebra, not music theory, so a core he can review in algebraic terms has real value. The sketch
(`p2_algebraic_core_sketch.py`, about 150 lines, 18/18 checks pass):

- **Intervals** form a free Z-module: an interval is (f, o, q) in Z³: steps on the line of fifths, octaves, and
  quarter-tones. Semitones = 7f + 12o + q/2. **Pitches** are points of the affine space over it. Projections:
  spelled pitch class = f in Z; chromatic pitch class = 7f mod 12 (Z12); quarter-tone class = (14f + q) mod 24 (Z24).
  This is the representation of the DCML pitch libraries (Pitches.jl: "intervals … a module over integers; pitches
  … points in this space"; Python twin `pitchtypes` is GPL-3).
- **Scales and modes** are windows of consecutive fifths: diatonic = 7, pentatonic = 5 (the maximally even sets of
  diatonic set theory). The seven modes are translations of one window relative to the tonic: Lydian [0,6], Ionian
  [-1,5], Mixolydian [-2,4], Dorian [-3,3], Aeolian [-4,2], Phrygian [-5,1], Locrian [-6,0].
- **Chords** are a root plus interval sets (M3 = 4 fifths, m3 = −3, P5 = 1, m7 = −2, A6 = +10).
- **Function** is the root's degree relative to the key: step = 4f mod 7, accidental = how many 7-fifth shifts
  outside the Ionian window. **Applied chords** are function evaluated in the key of the next chord (key + interval);
  **modulation** is a change of the key element.
- **Meters** are ordered partitions of the bar (5/4 = 3+2, 7/8 = 2+2+3); weight = depth in the partition tree.
  These weights equal music21's beat strengths exactly for 3+2/4, 2+2+3/8, 6/8 and 4/4.
- **Syncopation** is a note starting at a weaker position and held across a stronger one, scored by the weight
  difference (Longuet-Higgins & Lee). A push is that with offset at most an eighth.
- **Swing** is a monotone piecewise-linear map of each beat onto itself (2:1 sends ½ to ⅔).

**Glossary: device names as algebra** (each line is a checked case in p2 or p1):

| Name | Algebra |
|---|---|
| Secondary (applied) dominant V/x | dominant-quality chord whose root = root(next) + 1 fifth; function read in the key tonic + root(next) |
| Borrowed chord (modal mixture) | root or chord tones inside the parallel mode's window (Aeolian [-4,2]) but outside the key's own |
| Picardy third | final tonic with the M3 (+4 fifths) where the key's window holds the m3 (−3) |
| Neapolitan (bII6) | major triad on −5 fifths from the tonic, bass on its third |
| Augmented sixth (It/Fr/Ger) | chord on −4 fifths containing the A6 (+10 fifths above the bass); equal to a dominant seventh (m7 = −2) in Z12 because 10 ≡ −2 mod 12, distinct in Z; resolves by ±5 fifths (semitones) outward |
| Tritone substitution | dominant chord on root + 6 fifths; shares the guide tones mod 12 (B = Cb is 12 fifths apart) |
| Chromatic mediant | root ± 4 fifths (M3) or ∓3 (m3) with a quality change, outside the window |
| Dorian, Mixolydian … | translations of the diatonic window |
| Pentatonic / blues scale | 5-fifth window [-3,1] for minor pentatonic; blues adds the −6 ("blue fifth") |
| 12-bar blues | a sequence of degrees (0, −1, 0, 1, −1, 0) on bar groups 4+4+4; all chords dominant quality |
| 5/4 as 3+2, 7/8 as 2+2+3 | ordered partitions of the bar |
| Hemiola | a regrouping of the same span (3×2 vs 2×3) |
| Push, anticipation | syncopation with offset ≤ ⅛ before a stronger position |
| Swing, laid-back | the beat-local timing map, plus a constant shift |
| Motif transposition, inversion, retrograde | translation, negation, time reversal on the pitch module |

**Comparison:**

| | Algebraic core + thin theory layer | music21's theory directly |
|---|---|---|
| Size we write | core ~300–500 lines with tests, plus the same context rules, style data and performance layer | the context rules, style data and performance layer only |
| Clarity for Kirill | high: every rule is a formula | lower: names (RomanNumeral, figures), but the glossary above maps them |
| Correctness | ours to prove; p2 reproduces music21 where both answer | decades of use; 28/29 of our cases out of the box |
| Quarter-tones | Z³ makes them free | already there: `Pitch('C~4')`, cents `microtone` |
| Notation I/O, MusicXML/MIDI, tuplets, key finding, voice-leading checks | still music21 | music21 |
| Risk | a second model that drifts from the one we parse and export with | quirks above, handled by a small layer |

The algebra fits the domain well, and music21's own model is already that algebra in another vocabulary: a
`Pitch` is a letter step, an accidental, an octave and a microtone (the spelled module, with a chromatic
projection), an `Interval` carries the diatonic and chromatic parts, a mode is a scale rotation, and a
`TimeSignature` is a tree of beat groups. A second implementation would only re-derive what music21 computes, and we
would still need music21 for I/O. So the verdict: **not a separate core; use algebra as the language of the design
and the tests.** Concretely: the glossary above goes into the composing handbook, and each theory rule gets a
property test stated algebraically (for example "every mode is a translation of the Ionian window", "an aug6 chord
equals a dominant seventh mod 12 and differs in spelling", "music21 beat strength equals partition depth") and run
against music21. Kirill can review the formulas; the code calls music21.

## Recommendation: what to adopt, with licences

| Project | Use | Licence and commercial use | Activity |
|---|---|---|---|
| **music21** | theory model (Pitch, Interval, Key with modes, RomanNumeral, ChordSymbol, TimeSignature beat groups, Duration tuplets, voiceLeading, key finding), MusicXML/MIDI I/O | BSD-3: fine inside the Apache-2.0 songfirst repo and for songs that are sold; keep the notice | 2,658 stars, pushed 2026-12-20, v10.5.2 |
| partitura | optional: tonal-tension curves (spiral array), pitch spelling, key and time-signature estimation | Apache-2.0 | 387 stars, pushed 2026-12-07 |
| Tonal (tonal.js) | data reference only (key tables of secondary and substitute dominants, chord scales, voicings); JavaScript | MIT (docs site AGPL) | 4,307 stars, pushed 2026-12-18 |
| When in Rome | test corpus of human Roman-numeral analyses, read with music21 | CC BY-SA 4.0: use for tests and calibration; do not ship it inside songs | 99 stars, pushed 2026-05 |
| Impro-Visor, MMA | ideas for style files, swing, walking bass, roadmap bricks | GPL-2 / GPL: ideas only, no code in songfirst | Impro-Visor dormant since 2023-12; MMA active |
| mingus, abjad, pitchtypes, HarmTrace | not adopted | GPL-3 | mingus last push 2024-04; HarmTrace last upload 2017 |
| pychord | not needed (music21 covers chord symbols) | MIT | active |
| Band-in-a-Box, iReal Pro, Hookpad, Scaler, Captain, Logic, Ableton, AIVA, LANDR Composer (was Orb) | reference for what a style or feel contains | commercial, closed | n/a |

GPL note: importing a GPL library into songfirst would make the combined distribution GPL; the songs a user makes
are not affected, but the repo licence would be. Keep GPL projects as reading material.

## Slices by mechanism (not one per named device)

The audit's 15 slices collapse because each named device is a value of one mechanism, and music21 already supplies
the representation. Estimates are working days with tests; the honest number is four build slices plus acceptance.

1. **Harmony on music21** (about 3 d). Key = declared tonic + mode as a music21 `Key`; each chord symbol becomes a
   `RomanNumeral` in the local key; our layer adds the applied-chord target confirmed by the next chord, function
   classes (applied, mixture, N6, aug6, sub, mediant, Picardy), cadences read on harmonic change with a per-style
   policy, in-key share against the local scale plus chord tones, melodic resolutions from function (applied leading
   tone rises, seventh falls, aug6 outward, b6 to 5), keys per section with modulation as a key change. Replaces
   `Style.roles`, `chord_quality`, the degree tables, G3 and the cadence reader. Covers audit rows 3, 4, 5, 6, 16, 17.
   Unlocks: blues I7–IV7–V7 as functions, jazz ii–V of any degree and tritone subs, `F dorian` and modal moves for
   the soul-jazz song.
2. **Meter and rhythm on music21** (about 3 d). `TimeSignature` with groupings is the one source of beat weights
   (5/4, 7/8 and the rest come free); syncopation measured against those weights with a per-style tolerance (pushes,
   anticipations, named patterns such as tresillo); rhythm values as exact fractions (triplets); pickups; text-setting
   checks read the same weights; renderer and MIDI write the real time signature; the ACE caption carries it. Covers
   rows 1, 2, 10, 12, 13, 15, 18. Unlocks: shuffle and swing-era phrasing, straight-eighth funk pushes, odd meters.
3. **Style as data, form, and the briefs** (about 2 d). A style profile lists modes, the chord menu as Roman-numeral
   figures, cadence policy, syncopation tolerance and density, form templates (12-bar AAB, AABA 32, 16-bar vamp
   form), phrase lengths; the handbook gains the glossary; the brief prints the menu. Covers rows 9, 11, 14 (repetition
   with variation). Unlocks: the three acceptance styles as data, not code.
4. **Performance layer** (about 4 d). Pattern engine over chord spans and beat groups: walking bass, comping on
   Charleston and anticipation rhythms, riff/ostinato bass and piano, backbeat and shuffle kits; swing and feel as a
   beat-local timing map; tensions voiced. music21 has none of this; ideas from MMA and Impro-Visor style files.
   Covers rows 7, 8, 19 (accents). Unlocks: blues, jazz and the soul-jazz groove being audible.

Then **acceptance** (about 3 d): `blues`, `jazz_standard` and the modal soul-jazz Umka song, each composed, scored,
rendered and covered by ACE. Total about 12 build days plus 3, against 33. Deferred: voice types and duets (row 20),
dynamics beyond accents; they change the theory least.

## Why we missed them

- **The design said "use the library"; the build did not.** `2026-12-20-music-studio-pipeline-design-v2.md`
  (*The theory layer*) and the symbolic-music report planned music21 for Roman numerals, key estimation and voice
  leading. The scorer (3235ec39) and staged composer (28d9de6d), both 2026-12-20, wrote their own chord parser,
  function-from-root (`roles={0:"T",7:"D",5:"PD",2:"PD",...}`), two beat-weight functions and major/minor degree
  tables. music21 stayed at the edges (MusicXML export, the phrase corpus, the harness).
- **Built bottom-up around one song and one style.** Every rule was added to make the current Umka draft pass or
  fail; the style refactor (2026-12-21) generalised only the fields electro-swing needed.
- **Prior-art passes looked elsewhere.** Two surveys covered melody grading and lyric-to-melody models; none asked
  "which library already models keys, functions and meters", so the audit started from our code, not from a reference
  model, and listed each named device as work.
- **LLM trusted for vocabulary.** The drafts write rich chord symbols; we parsed them and never analysed them, so
  "V/V" and "Ger6" never existed as concepts in the checks.
- **Tests from our own drafts only.** Regression snapshots pin current behaviour; nothing tested the checks against an
  annotated corpus, which would have exposed root-only function on day one.

**Process gap and fix:** no reference-model step. Before writing a rule, name the library that models the concept
and test the rule against it and against an annotated corpus (When in Rome for harmony, music21 beat strengths for
meter). A code review compares the implementation with the design's "use X" lines. Add both to the handbook's
*Stage 6* checklist and to the review brief.

## What else we missed (beyond the backlog lists)

Each is basic in at least one framework above; the slice that would carry it is in brackets.

- **Voice leading between chords**: outer-voice parallels and hidden fifths (music21 `VoiceLeadingQuartet`); p3
  finds 0–8 melody-against-bass parallels per rated draft. [1]
- **Inversions and bass motion**: our roles ignore the bass; cadential 6/4, passing 6/4, stepwise bass lines (music21
  `inversion()`, Hookpad inversion digits). [1]
- **Non-chord-tone types**: passing, neighbour, suspension, appoggiatura, escape, anticipation; we only count in-key
  share. [1]
- **Harmonic rhythm** as a style parameter (changes per bar, faster before cadences). [3]
- **Hypermeter**: strong and weak bars in 2- and 4-bar groups, the same partition tree one level up. [2]
- **Phrase types**: period and sentence as checkable templates (the theory-basics doc names them; nothing checks
  them). [3]
- **Tension curves**: partitura's spiral-array tension per beat, for "rises to a climax, then falls". [3]
- **Chord-scale theory and avoid notes**: which melody notes sit well over each chord in jazz (Tonal `chordScales`,
  jazz-style report). [1]
- **Pitch spelling**: enharmonic consistency of key and chords (p3's D#/Eb case breaks Roman-numeral analysis). [1]
- **Round-trip analysis of our own output**: re-analyse every draft and rendered MIDI (key, Roman numerals, meter) and
  compare with what the spec declared. [1, 2]
- **Motif operations**: transposition, inversion, retrograde, augmentation, sequence as operations on the pitch and
  time modules (EMI's recombination, music21 stream transforms). [3]
- **Registers and ranges per instrument**, so voicings and bass lines stay idiomatic. [4]

## Sources

- New archive `sources/2026-12-21-music-frameworks/`: music21 module docs (roman, meter, scale, voiceLeading,
  harmony, duration, harmonicFunction, neoRiemannian, chord, expressions, articulations, reduceChords, figured bass,
  advanced meter guide), music21 licence; Tonal README and packages (key, mode, roman-numeral, time-signature,
  rhythm-pattern, voicing, progression, chord, scale, duration-value, pcset); pychord, mingus, abjad and Impro-Visor
  licences and READMEs; partitura musicanalysis docs and licence; When in Rome and AugmentedNet READMEs; Hamanaka GTTM
  page; Band-in-a-Box features, iReal Pro, Hookpad home, Hooktheory TheoryTab, books and API docs, Scaler, Captain
  Plugins, Ableton 12 MIDI tools, Logic Session Players, AIVA, LANDR Composer (Orb's old address), MMA; Magenta
  README, MusicVAE, Coconet, Performance RNN; FIGARO README and arXiv; Composer's Assistant README and CA2 arXiv;
  Music Transformer and MuseCoco arXiv; Wikipedia GTTM, EMI, Continuator, set theory (music), neo-Riemannian theory,
  transformational theory, diatonic set theory, maximal evenness, Mazzola; HarmTrace on Hackage; MusicTheory.jl,
  Pitches.jl and pitchtypes READMEs; `gh/repo-stats.tsv` (licence, stars, last push for 27 repos).
- Failed and logged: Melisma pages (timeouts), Rohrmeier 2020 (403), several Wikipedia pages (404), Band-in-a-Box
  RealTracks, Hookpad manual, Impro-Visor README, Euterpea README, Flow Machines, pitchtypes docs. CHORAL, Steedman
  1984, Longuet-Higgins & Lee 1984 and Melisma details are from memory and marked *(not fetched)*.
- Reused: `sources/2026-12-20-symbolic-music/` (music21 and partitura licences, AMT, ChatMusician, MuseCoco, MIDI-LLM),
  `sources/2026-12-20-music-theory/report.md` (music21 voice leading, key finding, neo-Riemannian),
  `sources/2026-12-21-jazz-style/` (Impro-Visor, MMA, Band-in-a-Box), `sources/2026-12-21-composer-fundamentals/`
  (Witek 2014, Toussaint), `sources/2026-12-20-lyric-melody-prior-art/` (TeleMelody, ReLyMe, ROC, SongMASS).
- Probes: `exp_output/music_frameworks/` (p1–p4, progress, report).
