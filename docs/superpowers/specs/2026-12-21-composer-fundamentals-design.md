# Composer fundamentals on music21: design

Classification: **architectural**. The fact that decided it: this replaces the hand-rolled theory in
`scripts/music_spec/` (chord function, beat weights, scale-degree tables, the key parser) and changes interfaces
that `scripts/music_symbolic/` (the renderer, MIDI writers, textures) and the ACE cover driver depend on.

Basis, in reading order: the approved outline (Kirill, 2026-12-21: "Start the plan"; its four slices, guards and
deferrals are binding), `docs/research/2026-12-21-music-frameworks-comparison.md` (music21 passes 28 of 29 audit
cases; its quirks), `docs/research/2026-12-21-composer-fundamentals-audit.md` (the failing cases, rows 1–20),
`docs/music-backlog.md` *Styles and meter* (Kirill's steers), `2026-12-20-music-studio-pipeline-design-v2.md`
*The theory layer* (which already said "use music21"), and the handbook
`docs/research/2026-12-20-composing-process-handbook.md`. Four design probes, written for this spec, are in
`exp_output/composer_fundamentals_design/probes/` (d1–d4, results next to each).

Kirill's steers that bind the design: build, not just test ("when we want blues or jazz they become the tools we
use"); fundamentals before genres; slice by mechanism, not by named device ("let's not make every weird Italian
name into a slice"); algebra as the language of the glossary and the property tests, not a second core;
instrumental sections out of scope; the target is blues, then jazz_standard, then a modal soul-jazz Umka song in
the manner of a 1964 Blue Note modal tune (style only: no quotation, no artist name in filenames or captions).

How to read the marks: **Your call** = a choice the outline did not make and a builder could settle without changing
what gets built. **Ruling** = an owner-level choice made here so the work can proceed:
`Ruling: <decision> — <why> — <cost if wrong>`. All rulings are collected in *Open items* at the end.

## What the design probes found (new since the comparison)

- **music21 cannot read our chord symbols (d1).** Of 110 spellings our parser accepts, music21's `ChordSymbol`
  agrees on 60, differs on 12 (a `13` chord gains the 11th, `C69` loses its fifth and third, `C-` is C-flat) and
  raises on 38 (`maj9`, `6/9`, `7alt`, `ø`, `Δ`, `m(maj7)`, `13sus4`, `7(b9,#11)` …). Worse, `Bb7` silently reads
  as **B7** and `Ebm7` raises: music21 spells flats with `-`. The comparison's master table ("chord symbols parse")
  and its p4 note ("sharp roots survive") missed this; p4's own output shows `Bb7 root B`. Our MusicXML exporter
  already works around it (`to_musicxml.chord_symbol` converts flats and falls back to our parse).
- **Two weight scales (d2).** music21's `beatStrength` is rank-equivalent to our `Spec.metric_weight` in 2/4, 3/4,
  4/4, 6/8 and 12/8 and finds the right group starts in `3+2/4` and `2+2+3/8`, but on another numeric scale
  (4/4 beat 2 is 0.25 there, 0.5 here). Our validators test thresholds (`>= 0.5` is a beat, `== 1.0` a downbeat), so
  the numbers must stay on our scale. `styles.weight` and `Spec.metric_weight` disagree on sixteenths, 2/4 beat 2
  and the 6/8 mid-bar, but never across those two thresholds, so no verdict differs today.
- **Today's guard set passes (d3).** All ten Umka v3 drafts and the three electro-swing acceptance drafts pass every
  gate; the electro-swing staged sets and the v3 final ("f") sets pass every stage. The electro-swing drafts and
  staged sets are **not** in the regression snapshot (`scripts/music_spec/style_regression.py`); they must be added
  before any theory changes.
- **The applied-chord mechanism works, with two traps (d4).** Reading a chord in the key of the chord that follows
  gives `V7` for D7→G and C7→F and `viio7` for F#dim7→G, as the algebra says. But music21's figure strings carry
  figured-bass noise (`V75#3`, `bVI7#5#3`), so we read its structured fields, not its strings; and a plain diatonic
  triad also reads as V in the next chord's key (Bb→Eb in Bb major), so the rule needs a dominant-quality chord or a
  major triad that is not diatonic. Modal keys work (`F dorian`: Fm7 = i7, Bb7 = IV7, Dm7 = vi7). A weight table for
  a meter on a twelfth-of-a-quarter grid (sixteenths and triplet eighths) has five levels and takes 0.05 s for seven
  meters.
- **The vendored ABC dialect is fixed (read in `abc_native.py`, not edited).** `K:` takes only major and minor keys,
  `M:` only `n/d`, durations only from a fixed set (no tuplets), and 15 chord qualities. Modes, beat groupings and
  triplets cannot live in the ABC.
- **music21 10.5.2 is already in `.venv-music`**, and the baseline is green: 515 tests pass in 53 s.

## Requirements

**Purpose.** The composer, its validators, its scorers and the renderer understand harmony, meter and rhythm well
enough that blues, jazz_standard and modal soul-jazz are data on top of shared tools, not code per genre.

**Must hold (from the outline and the backlog):**
- music21 is the theory model (pitches, intervals, keys with modes, Roman numerals, time signatures with beat
  groups, tuplets, voice-leading tests, MusicXML/MIDI I/O). Our hand-rolled function table, beat-weight functions,
  degree tables and key parser are **replaced, not wrapped**.
- Our own code only where music21 stops: the applied-chord target confirmed by the next chord, always the declared
  key, a syncopation measure, style data, form and briefs, the performance layer.
- Every theory rule is tested against music21 (property tests stated algebraically) and, for harmony, against an
  annotated corpus.
- The existing Umka v3 drafts and the electro-swing drafts still check; every score change is listed and justified.
- Tests run only as `/home/newub/w/vamp-interface/.venv-music/bin/python -I -m pytest tests/music_spec tests/music_symbolic tests/ace_cover -q`.
- Licences: music21 BSD-3 (keep the notice); partitura Apache-2.0, optional; When in Rome CC BY-SA 4.0, tests only,
  never inside a shipped package; GPL projects (Impro-Visor, MMA, mingus, abjad, pitchtypes, HarmTrace) as ideas
  only.

**Success.** Each slice's acceptance tests pass; the guard set's verdicts are unchanged or every change is in the
score-change report with a reason; the three acceptance songs (GPU-gated) compose, check, render and cover.

**Out of scope:** instrumental sections (Kirill's ruling); voice types and duets; dynamics beyond accents; the
songfirst port (Phase B, later, and without anything Umka); quarter-tones.

## Approaches considered

**Thin layer over music21 (chosen).** music21 objects are the model; our modules translate our inputs (lead-sheet
symbols, the staged artifacts, the ABC plus sidecar) into music21 objects once per draft, ask music21 what it knows,
and add the few context rules it lacks. Size we write: the context rules, style data, meter weights on our scale and
the performance layer. Risk: music21's quirks (over-labelling, spelling sensitivity, figure noise), each handled by
one named rule in our layer and pinned by a test. This is the comparison's recommendation and the outline's.

**Our own algebraic core, music21 for I/O only (rejected).** The comparison's p2 sketch (Z³ intervals, modes as
windows on the line of fifths, meters as partitions) reproduces music21 wherever both answer. But it is a second
model of the same facts that must agree with the one we parse and export with, and Kirill ruled it out ("algebra
only as glossary and property tests, no second core"). What we keep from it: the glossary and the properties.

**Keep our functions, add music21 checks beside them (rejected).** Cheapest first step, but it is the wrapping the
outline forbids: two models (roles by root and Roman numerals) would answer the same question differently, and every
validator would need to say which one wins.

**Read chord symbols with music21's `ChordSymbol` (rejected, see d1).** It misreads our flats silently and rejects a
third of our spellings; fixing that means a translation table as large as our grammar, plus fix-ups for `13`, `69`
and `alt`.

Ruling: the lead-sheet symbol grammar (`spec.QUALITY_INTERVALS`, `QUALITY_ALIASES`, `ALTERATIONS`,
`quality_intervals`) stays ours, rewritten to produce **spelled** music21 chords (intervals as music21 interval
names, root and bass spelled as written); music21 never parses a symbol string — the drafts and the vendored ABC are
written in our grammar, music21 reads `Bb7` as B7 and rejects 38 of 110 accepted spellings — if wrong, we keep about
150 lines of input grammar that a future music21 release could have replaced.

## Boundaries (seams)

Vocabulary from codebase-design: a **module** has an **interface**; a **seam** is where that interface lives.

- **music21 sits behind two modules, `harmony` and `meter`** (new, `scripts/music_spec/harmony.py` and
  `scripts/music_spec/meter.py`). The validators (`staged.py`), the scorers (`score_spec.py`, `phrase_check.py`,
  `align.py`), the renderer (`scripts/music_symbolic/`) and the brief builder (`staged_run.py`) import these two,
  never music21. The existing edge uses stay as they are: `to_musicxml.py` (export), `phrase_corpus.py`,
  `music_eval/evaluate.py`. Deletion test: delete `harmony` and the function, target, cadence and tendency
  questions reappear in every validator and scorer (today's state, the bug). It earns its keep.
- **Style is data** (`styles.py`), with no theory code in it: names of modes, menus of chord kinds, cadence
  patterns, syncopation numbers, form templates, texture names. `Style.role` and `Style.chord_tones` move out;
  `styles.weight` and `styles.felt` move to `meter`.
- **The performance layer is one new module in the renderer** (`scripts/music_symbolic/patterns.py`, plus
  `scripts/music_symbolic/feel.py` for the timing map). Its interface takes chord spans already read by `harmony`, the
  bars' `Metre`s and a texture name; it returns notes and drum hits. It never parses a symbol or a meter itself.
- **The ABC plus sidecar stays the draft format.** Anything the vendored dialect cannot say travels in the sidecar,
  as full chord symbols already do. `spec.load_draft` is the only reader that joins them.
- `score_spec` must still not import `staged` (existing rule); both import `harmony`, `meter` and `styles`.

## Vocabulary

Terms this design coins or sharpens. They go into the handbook's glossary (*Theory as algebra*, below) with the
algebraic line next to each; there is no separate `GLOSSARY.md` (your call: the outline puts the glossary in the
handbook, and one place is enough).

- **Declared key**: the key the plan, lead sheet or sidecar states, tonic plus mode (`F dorian`, `Cm`, `Eb`).
  Validators and scorers read every chord and note against it. Never a key music21 estimates.
- **Local key**: the declared key in force at a time; it changes only at a declared key change.
- **Chord reading**: one chord symbol understood in its local key and its context: degree, alteration, quality
  class, inversion, kind (diatonic, applied, mixture, Neapolitan, augmented sixth, tritone sub, backdoor, mediant,
  common-tone, passing diminished, Picardy, modal), function, and for an applied chord its target and whether the
  next chord confirms it.
- **Applied target**: the chord an applied chord leans to; **confirmed** when the next chord is that target, another
  applied chord in a chain, or a named deceptive move.
- **Metre**: a bar's time signature with its beat groups, and the weights of every position in it on our five-level
  scale (downbeat 1, secondary group start 0.75, beat 0.5, division 0.25, subdivision 0.125).
- **Syncopation**: a sung onset at a weaker position held across a stronger one; its size is the weight difference.
  A **push** is a syncopation of at most an eighth onto a beat.
- **Feel**: the timing map applied at render time (straight, swing ratio, shuffle, laid-back offset).
- **Texture**: a named set of accompaniment patterns (bass, keys, drums) a style uses.

## Architecture and data flow

```
lyrics + staged artifacts (plan, harmony, skeleton, rhythm, surface)        ABC + sidecar (drafts)
        │                                                                        │
        ▼                                                                        ▼
  staged.validate_*  ──►  harmony.analyse(symbols, key, style) ◄── spec.load_draft ──► Spec (bars with Metre,
        │                 meter.Metre(ts, groups).weight(pos)                          keys per section, chords
        │                 styles.<profile> (data)                                      as readings, notes)
        ▼                                                                        │
  staged.assemble ─► lead sheet ─► compose.py ─► ABC + sidecar                   ▼
                                                                         score_spec / phrase_check / align
                                                                                 │
                                                                                 ▼
                         music_symbolic.score.build_song (any Metre) ─► patterns.render(texture) ─► feel.apply
                                                                                 │
                                                                                 ▼
                                          MIDI (real time signatures) ─► guide.py (meter in meta) ─► ACE cover
                                                                         driver (timesignature + caption words)
```

music21 objects are built once per draft or per stage call (`harmony.analyse` takes a whole progression;
`Metre` is cached per time signature), so the theory pass costs what the comparison measured: 1.25 s import once,
0.1–0.4 s per draft.

## Harmony slice (about 3 days)

### What music21 does and what is deleted

music21 supplies: `key.Key(tonic, mode)` for all seven modes plus harmonic and melodic minor; `roman.RomanNumeral`
and `romanNumeralFromChord` (degree, front alteration, quality, inversion, seventh); augmented sixth tests
(`isItalianAugmentedSixth` and friends); `analysis.harmonicFunction` for T/S/D of diatonic chords;
`voiceLeading.VoiceLeadingQuartet` for parallels and resolutions; scale objects for pentatonic and blues
collections; pitch spelling in a key.

Deleted, with their callers moved to `harmony`:

| Deleted | Where | Replaced by |
|---|---|---|
| `Style.roles`, `Style.role`, `Style.role_needs_quality` | `styles.py` | `ChordReading.function` and `.kind` |
| `Cadence.last`, `Cadence.prev` as roles | `styles.py` | cadence patterns over chord readings (*Cadences*) |
| `staged.chord_roles` | `staged.py` | `harmony.analyse` |
| `staged.degree` (the degree table) | `staged.py` | `KeySpec.degree(pitch)` (music21 `getScaleDegreeAndAccidentalFromPitch`) |
| `staged.key_of` (major/minor regex) | `staged.py` | `harmony.parse_key` |
| `spec.MAJOR`, `spec.MINOR`, `Spec.scale`, `Spec.tonic`, `Spec.minor` | `spec.py` | `Spec.key_at(t)` → `KeySpec` (`.pcs`, `.degree`) |
| `phrase_check.MAJ`, `phrase_check.MIN` | `phrase_check.py` | `KeySpec.degree` |
| `staged.FLAT_KEYS`, `staged.pitch_name` | `staged.py` | `KeySpec.spell(midi)` (music21 spelling in the key) |
| the cadence block of `score_spec.harmony_scores` (root tests against tonic, +7, +5, `other_dominants`) | `score_spec.py` | `Progression.cadence_at` |
| `Chord.triad` | `spec.py` | kept only as the YuE2 D.1 label, computed from the reading (your call: the label is a report format, not theory) |

Kept as our input grammar (Ruling above): `QUALITY_INTERVALS`, `QUALITY_ALIASES`, `ALTERATIONS`,
`quality_intervals`, `parse_chord`, `native_symbol`, now producing spelled chords. Kept as style vocabulary:
`chord_quality` (the classes dom, maj, m7, m6, mmaj7, m, hdim7, dim7, dim, aug, sus key the style's extension tables;
music21's `quality` is coarser and its `isDominantSeventh` rejects a 13th chord). Kept as a held-out measure:
`score_spec.ks_key`, `key_weight`, `held_out_scores` (pitch-class only, so spelling cannot break it; your call:
for a modal declared key a window scores 1.0 when its estimate has the same diatonic collection as the mode).

### Interface of `harmony`

```python
@dataclass(frozen=True)
class KeySpec:                      # the declared key
    tonic: str                      # spelled, e.g. "Eb", "F#"
    mode: str                       # major, minor, dorian, phrygian, lydian, mixolydian, aeolian, locrian,
                                    # harmonic_minor, melodic_minor
    @property pcs -> frozenset[int]          # the mode's collection
    def degree(self, pitch) -> tuple[int, int]   # (1..7, alteration in semitones) of a MIDI pitch or spelled name
    def spell(self, midi: int) -> str        # the name in this key ("Eb4" in Cm, "D#4" in E)
    def abc_key(self) -> str                 # the native ABC K: with the same signature (see *Draft format*)

def parse_key(text: str) -> KeySpec          # "Eb", "Cm", "F dorian", "D mixolydian"; ValueError names the forms

@dataclass(frozen=True)
class ChordReading:
    symbol: str; root: str; bass: str; pcs: frozenset[int]; quality: str   # quality = chord_quality class
    degree: int; alteration: int; inversion: int; seventh: bool
    kind: str        # diatonic | applied | mixture | neapolitan | aug6 | tritone_sub | backdoor | mediant |
                     # common_tone | passing_dim | picardy | modal | chromatic
    function: str    # T | S | D for functional kinds; colour | passing | embellishing otherwise
    target: str | None      # applied chords: the target figure ("V" for V7/V)
    confirmed: bool | None  # applied chords: does the next chord confirm the target
    figure: str      # our display figure: "V7/V", "bVI", "Ger6", "subV7/ii", "bII6", "IV7"

class Progression:                    # one call per line or per song; music21 objects built once
    readings: list[ChordReading]
    def cadence_at(self, end: int, style) -> str | None   # the style's cadence name read at index `end`
    def tendencies(self, i: int) -> list[Tendency]        # (pitch class, direction, reason) that must resolve

def analyse(symbols: list[str], key: KeySpec, style, next_symbol: str | None = None) -> Progression
def note_role(pitch: int, reading: ChordReading, key: KeySpec, style) -> str
    # chord_tone | extension | blue | scale | outside  (extension = the style's tensions or the chord scale's)
def nonchord_type(prev: int | None, pitch: int, nxt: int | None, held_from_previous_chord: bool) -> str
    # passing | neighbour | appoggiatura | escape | suspension | anticipation | unprepared
def outer_voice_motion(melody, bass) -> list[Motion]     # VoiceLeadingQuartet: parallel 5/8, hidden, outward
def chord_scale(reading: ChordReading, key: KeySpec, style) -> tuple[frozenset[int], frozenset[int]]
    # (available tones, avoid notes)
```

`analyse` raises `ValueError` naming the symbol for an unreadable chord (as `parse_chord` does today). It never calls
music21's key finder.

### Rules our layer adds (the "about 30 lines" and their neighbours)

**Order of reading (builder check).** A chord is read in two steps.

1. **The style's menu first.** If the style's `chord_menu` has an entry whose figure matches the chord in the local
   key (for example blues `I7`, `IV7`, `V7`; modal_soul_jazz `bVI7`, `VI7`), the entry decides `kind` and `function`
   (blues `I7` is T, stable; modal colour chords are colour). The rules below do not re-read it, and no "unconfirmed
   applied chord" violation is raised for it.
2. **The general rules otherwise.** Everything else goes through the rules below.

A menu entry that is itself an applied figure (`V7/ii`, `subV7/V`) is only permission: it still goes through the
applied rule and still needs its target, so jazz_standard keeps the check that is its point. Each chord has one
reading, and its resolution duties come from that reading (a blues `I7`'s seventh need not fall). Because a reading
now depends on the style, the cache key includes the style (see *Error handling*). Mediants are measured from the
previous chord's root (a third away, either direction); a style may also list a mediant figure in its menu. Ruling:
menu-declared readings take precedence over the general rules, except for applied figures — the target styles' own
vocabulary (blues I7–IV7–V7, the Dorian song's bVI7 and VI7) would otherwise fail their own harmony stage — if wrong,
a style menu could hide a real error behind a listed figure; the corpus test runs with the neutral `common_practice`
menu, so the general rules stay tested on their own.


- **Applied target confirmed by the next chord.** A chord is a candidate when it has dominant quality (`dom`, any
  7/9/13, altered), is a diminished or half-diminished seventh, or is a major triad not diatonic to the local key.
  It is read in the key of the next chord (tonic = next chord's root, mode from its third, as d4); if that reading is
  V, V7, vii°, vii°7 or viiø7 and the next chord is not the local tonic, it is `applied` with `target` = the next
  chord's degree in the local key and `confirmed = True`. A candidate followed by another applied chord whose target
  it is, or by a style-named deceptive move (V7/x to the chord a step above x), is `confirmed = True` too.
  Otherwise it keeps music21's plain reading (`kind = chromatic`, for example II7) and the harmony validator says
  what is wrong: "D7 is V7/V: it should go to G (or to another applied chord)". This answers both quirks the
  comparison found: `preferSecondaryDominants` is never used (it over-labels the Eb in C minor and the tonic Bb), and
  the default's II7 is never accepted as an applied chord without its target.
- **Tritone substitute and backdoor.** A dominant chord whose root is a semitone above the next chord's root is
  `tritone_sub` with that target (subV7/x); bVII7 to I is `backdoor`. Both are dominant function. These were
  electro-swing-only roles; they become shared kinds that each style's menu allows or not.
- **Mixture, Neapolitan, augmented sixths, mediants, common-tone and passing diminished**: from music21's reading
  (front alteration, `isAugmentedSixth` family, bII in first inversion, root a third away with a quality change,
  dim7 sharing the root of the next chord, dim7 between chords a step apart), mapped to `kind` and `function`
  (mixture keeps the function of the chord it replaces; N6 and aug6 are S; mediants are colour; ct°7 is
  embellishing; passing °7 is passing).
- **Picardy.** A final tonic with a major third in a minor key is `picardy`, function T.
- **Modal kinds.** In a modal key every chord built on the mode's collection is `modal` with its degree in the mode;
  function is colour except the tonic (T). Modal cadences are named in the style (*Cadences*).
- **Display figures.** Built from music21's structured fields (degree, front alteration, quality, inversion, seventh)
  plus our target; never music21's figure string, which carries figured-bass noise (d4).
- **Declared key only.** `Spec.key_at(t)` comes from the plan, the lead sheet's `key:` per section, or the sidecar;
  `analyse` takes it as an argument.

### Cadences on harmonic arrival

A cadence is read on harmonic change, not on the last two symbols: repeated readings of the same chord are merged
before the arrival and the approach are taken, so `G7 C | C` is a V–I (audit p3, *held tonic*). A style lists its
cadences as patterns over readings:

```python
Cadence(name="PAC", approach={"function": "D"}, arrival={"degree": 1, "function": "T"},
        skeleton_degrees={1}, needs="V (or V7) then I at the end of the line")
```

Picardy counts as an arrival on the tonic. A blues `I7` counts as a tonic arrival in a style whose menu lists I7 as a
tonic. Modal cadences are patterns too (`IV7 → i`, `bVII → i`, `bVI7 → i`, `i` held). The score's cadence number
uses the same reading, so the Picardy third stops scoring 0.0.

### Melody rules and the fair in-key share

- **G3 (in-key share)** counts a sung note as in context when its pitch class is in the local key's mode collection,
  in the sounding chord's tones or the style's extensions, or a style blue note. The 0.8 threshold stays. A melody
  that sings the leading tones of its secondary dominants, a mixture melody, a blues line and a Dorian vamp pass; a
  random chromatic line still fails (audit p1/p3 cases as tests).
- **Tendencies** come from the reading: the global leading tone rises into a tonic arrival (style switch as today),
  an applied chord's third rises to its target's root, the seventh of any dominant-quality chord falls (not only plain
  7ths: the handbook's Known gap L6 closes), an augmented sixth resolves outward (fixes "the seventh of Ab7 must
  fall" on a German sixth), b6 falls to 5 under mixture, b2 falls to the leading tone after a Neapolitan.
- **Non-chord tones** are classified, and the surface rule "a note outside the chord must be reached or left by
  step" becomes "its type is one the style allows". Common practice allows every type except `unprepared` (leap in
  and leap out), which is exactly today's rule; the change is that messages name the device.
- **Outer-voice motion** (melody against the chord bass at chord changes) via `VoiceLeadingQuartet`.
  Ruling: parallel fifths and octaves are a reported score (`outer_parallels`, held out of the total) for every
  existing style, and a violation only in a style that sets `voice_leading.parallels = "forbid"` (none yet) — the
  comparison's p3 found 0–8 such parallels in rated drafts, which pass today and must keep passing — if wrong, a
  draft with audible parallels passes until a style forbids them.
- **Inversions and bass motion.** Slash chords become inversions in the reading. A second-inversion chord must be
  cadential (I6/4 before V, read as part of the dominant), passing or pedal; the check is on for common practice.
  The existing `bass_motion` score reads the reading's bass (no number changes for root-position drafts).
- **Chord scales** (jazz styles): each reading gets a chord scale from the key and its kind (ii7 Dorian, V7
  Mixolydian, V7/ii Mixolydian b13, V7/iii Phrygian dominant, Imaj7 Ionian or Lydian, subV7 Lydian dominant) with
  avoid notes. In blues, jazz_standard and modal soul-jazz a sung note on a strong position that is an available
  tension counts as stable; electro_swing keeps its own extension table (guard).
- **Pitch spelling.** `KeySpec.spell` replaces `pitch_name`/`FLAT_KEYS`; `assemble` writes notes spelled in the
  local key. Existing ABC files are not rewritten.

### Keys per section

A section may declare its own key (`key:` line after a `% section` in the lead sheet; `[K:]` in the ABC; a `keys`
list in the sidecar for modes the ABC cannot carry). `Spec.keys` holds `(start, KeySpec)`. G0 accepts a key change at
a section start (direct modulation) or after a pivot chord (diatonic in both keys); it rejects one in mid-line.
Tonicisation stays inside a key, as applied chords. Ruling: a modulation exists only where the draft declares one;
there is no cadence-confirmed key detection — Kirill's rule is "always the declared key", and music21's windowed key
finder misread a C→G pivot as D (p3) — if wrong, a song that modulates without declaring it gets its new-key chords
read as chromatic in the old key and fails the applied-target rule with a clear message.

### Acceptance tests (harmony)

- `tests/music_spec/test_harmony.py`, parametrised from audit p1 (`vocabulary`, `validate_harmony`,
  `validate_surface`, `scores`) and frameworks p1 (the 29 cases): each device's kind, function, target and figure in
  C major and C minor; D7→G confirmed, D7→C unconfirmed with the message; Eb→Cm in C minor not applied; Bb→Eb in Bb
  not applied (d4 trap); Ger6 resolving outward passes, the old false flag gone; Picardy cadence scores as a tonic;
  `G7 C | C` reads as PAC; `F dorian` parses, its IV7 and i7 read as modal, a Dorian vamp passes G3; the D#-minor
  draft and its Eb-minor respelling give the same figures under their declared keys.
- Validator-level: a secondary-dominant melody and a mixture melody pass G3, a random chromatic melody fails; a key
  change at a section start passes G0, one in mid-line fails; a pivot modulation to V passes.
- Corpus: `test_harmony_corpus.py` against a When in Rome subset (*Testing*).
- Property tests: *Theory as algebra*.

## Meter and rhythm slice (about 3 days)

### What music21 does and what is deleted

music21 supplies `meter.TimeSignature` with beat groups (`3+2/4`, `2+2+3/8`, compound 6/8 and 12/8), its accent
hierarchy (`beatStrength`), `barDuration`, `duration.Tuplet` with exact fractions, and pickups (`paddingLeft`).

Deleted, callers moved to `meter`:

| Deleted | Where | Replaced by |
|---|---|---|
| `Spec.metric_weight` body, `Spec.beat_length` | `spec.py` | `Spec.metric_weight(t)` stays as the seam (finds the bar, asks its `Metre`); the body goes |
| `styles.weight`, `styles.METERS` (bar lengths in 32nds) | `styles.py` | `Metre.weight`, `Metre.bar_quarters` |
| `styles.felt`, `styles.felt_position` | `styles.py` | `meter.felt` (same rule, in quarters) |
| `staged.beat_eighths` (compound only for 6/8 and 12/8) | `staged.py` | `Metre.beat_quarters` |
| the `sync` count in `score_spec.rhythm_scores` | `score_spec.py` | `meter.syncopations` |

### Interface of `meter`

```python
class Metre:                           # cached per (time signature, groups)
    def __init__(self, ts: str, groups: str | None = None)   # "5/4", groups "3+2"; "7/8", "2+2+3"
    bar_quarters: Fraction; beat_quarters: tuple[Fraction, ...]; group_starts: tuple[Fraction, ...]
    def weight(self, pos: Fraction | float) -> float   # our scale: 1, 0.75, 0.5, 0.25, 0.125
    def is_beat(self, pos) -> bool; def is_downbeat(self, pos) -> bool
    def ace_timesignature(self) -> tuple[str, str]     # (field value, caption words), see *ACE*

def hyper_weight(bar_index: int, group_bars: int = 4) -> float   # strong and weak bars, one level up
def syncopations(onsets_durations, metre_at) -> list[Syncopation] # Longuet-Higgins & Lee: held across stronger
def felt(onset, next_onset, push_offsets, metre_at) -> Fraction   # the push rule, unchanged in meaning
```

`Metre.weight` is a lookup in a table built once by rule on a grid of a twelfth of a quarter (sixteenths and
triplet eighths, d4), and is then checked against music21: the property test requires the same ranking as music21's
`beatStrength` on that grid. The table is not made by mapping music21's levels onto our five values in order: music21
has only four levels in 2/4, 3/4 and 6/8, so that mapping would give 3/4 beat 2 a weight of 0.75 instead of today's 0.5
(builder check). Positions off the grid take the weight of the next level down
(0.125). Ruling: weights stay on our five-level scale and are required to be rank-equivalent to music21's
`beatStrength`, not equal to it — every threshold in the validators (`>= 0.5` is a beat, `== 1.0` a downbeat, `<= 0.25`
syncopated) and every calibrated score is on our scale, and d2 shows the old meters reproduce exactly — if wrong, a
future rule that wants music21's raw numbers needs a second accessor.

For the five meters we allow today the table must reproduce `Spec.metric_weight` exactly (property test and guard).
New: `3+2/4` and `2+3/4`, `2+2+3/8` and `3+2+2/8`, `7/4` as `4+3`, `9/8` as `2+2+2+3`; group starts are beats; in a
bar of two or more groups the first group start after the downbeat is the secondary strong position (0.75), the
rest 0.5. This group rule applies to the new grouped meters only; the five existing meters keep today's
`Spec.metric_weight` table exactly (2/4, 6/8 and 12/8 differ from the group rule, and the guard wins).

### Syncopation tolerance per style

A style's `syncopation` data: `push_offsets` (quarters), `max_push_share` per song, `named_patterns` (for example
tresillo 3+3+2 eighths, positions not charged as pushes), a `band` for the share of syncopated stressed syllables
(the inverted U of Witek 2014: score falls outside it, not a gate), `max_short_share`, `max_equal_run` and a
`sixteenth_density` band. The fields `push_offsets`, `max_push_share`, `max_short_share`, `max_equal_run` exist and
keep their values. Ruling: `common_practice` keeps no pushes and its current caps — Umka v3 is a common-practice song
and its drafts must check unchanged; pushes arrive with the blues, jazz_standard and modal soul-jazz profiles — if
wrong, a pop song in the common-practice profile cannot use anticipations until a `pop` profile exists (deferred).

### Triplets and pickups in the staged format

- **Triplets.** A rhythm token may be an exact fraction of an eighth (`2/3` is a triplet eighth, `4/3` a triplet
  quarter). A tuplet group must start on a beat or a division and fill it exactly. The search in `rhythm_feasible`
  and `min_pushes` stays on the half-eighth grid (your call: triplets are written by the composer, not searched for).
- **Pickups.** A line's rhythm may start with `pickup: n` (eighths before its first barline): those syllables sound
  in the previous line's last bar, whose held end must still meet the held-end rule; the first line's pickup goes into
  an intro bar of rests. Stress rules read the weights of the previous bar's positions. A style says whether pickups
  are allowed (`form.pickups`).
- Lines of 1–8 bars where the style allows (today 1–4).

### Draft format: what the sidecar carries

Ruling: whatever the vendored ABC dialect cannot write travels in the sidecar, as full chord symbols already do —
`keys` (declared key per section with mode), `meter_groups` (per bar or per section, for example `"3+2"`) and
`timing` (exact onset and duration per vocal note, present only when a draft has tuplets); the ABC gets the nearest
native form: the mode's key signature as the relative major or minor (`F dorian` → `K:Cm`), the plain `M:5/4`, and
tuplet notes rounded to the 32nd grid with the beat sums kept exact — `abc_native.py` is vendored and must not be
edited, and the sidecar pattern already works for chords — if wrong, a third-party ABC reader sees an approximate
rhythm and a plain key signature (our tools never do). G0 fails when the sidecar and the ABC disagree beyond a 32nd
per note or on any beat sum. `spec.load_draft` is the one place that joins them. A draft without these fields reads
exactly as today (major or minor from `K:`, default groups, ABC timing).

### Real time signature through MIDI, renderer, guide, caption and the cover driver

- `music_symbolic.score.build_song` accepts any meter `Metre` supports (the "only 4/4 is supported" error goes); the
  nocturne left hand arpeggiates per beat group; the electro_swing texture still needs 4/4 and says so.
- `midi_io.write_score_midi` and `write_vocal_midi` write a time-signature event at every bar whose meter changes,
  from `Spec.bars` (today always 4/4).
- `guide.py` reads the bar length from the build's `score.json` meter (today `bar_s = 240 / bpm`) and writes `meter`
  and `ace_timesignature` into the guide meta.
- `exp_output/final_v3/scripts/ace_common.caption(name, bpm, meter=None)` adds meter words when the meter is not 4/4
  (`"in 6/8"`, `"12/8 shuffle"`, `"in 5/4"`); 4/4 captions stay byte-identical (`test_existing_captions_unchanged`).
- The live cover driver `exp_output/ace_ru_cover/scripts/run_cover.py` sends `timesignature` from the guide meta
  instead of the literal `"4"` (old meta without the field: `"4"`).

**ACE.** Its time-signature field takes 2, 3, 4 or 6 only (`acestep/constrained_logits_processor.py`, audit). Map:
2/4 → "2", 3/4 → "3", 4/4 → "4", 6/8 → "6", 12/8 → "4" with "12/8" in the caption. Ruling: a meter ACE cannot
name sends its **number of beat groups** when that is 2, 3, 4 or 6, else "4" (5/4 as 3+2 → "2", 7/8 as 2+2+3 → "3",
7/4 as 4+3 → "2", 9/8 as 2+2+2+3 → "4"), and the caption names the real meter in words; the guide's timing carries
it — the field cannot say 5 or 7, and cover mode follows the guide's timing — if wrong, ACE may smooth an odd meter
into an even one; we would hear it at acceptance, and none of the three acceptance songs is in an odd meter.

Ruling: only the live cover driver (`exp_output/ace_ru_cover/scripts/run_cover.py`) and `final_v3/scripts/run_ace.py`
(the plain-mode driver the tests cover) change; the older spike copies (`ace_cover`, `ace_ru_g4`, `guide_pitch_*`,
`spike_no_voice`, `ace_aas`, `ace_stress`) keep `"4"` — they are frozen records of finished experiments, and the
no-voice spike is running alongside — if wrong, someone re-running an old spike on a 3/4 song gets a 4/4 field.

### Acceptance tests (meter and rhythm)

- `tests/music_spec/test_meter.py`: the weight grid for every meter (from audit p2 `weight_grids`), exact equality
  with the old `Spec.metric_weight` for 2/4, 3/4, 4/4, 6/8, 12/8; rank equivalence with music21 for all meters;
  `3+2/4` puts 0.75 on beat 4; `2+2+3/8` puts beats on eighths 0, 2, 4.
- Staged: `validate_plan` accepts `5/4` with groups in a style that allows it; a 3/4 and a 6/8 staged draft build end
  to end (audit p2 `compose_build_meters`, `render_build_song`); a triplet line round-trips through the sidecar and
  MIDI with exact onsets; a pickup line passes the stress rule and renders on the right beat (audit p2
  `anacrusis_line_pickup`); a line that only fits with pushes passes under a pushing style and fails under
  common practice (p2 `validate_rhythm`).
- Syncopation: `syncopations` on the tresillo, a push, a held offbeat and a rest-broken offbeat; named patterns are
  not charged as pushes.
- MIDI: a 3/4 song's MIDI carries `3/4` (read back with mido); the guide meta of a 6/8 build has `"6"`; the cover
  workflow built from it carries `"6"`; captions for 4/4 unchanged.

## Style as data, form and the briefs slice (about 2 days)

`Style` (in `styles.py`, data only) grows these fields; every default reproduces today's behaviour, and
`common_practice` and `electro_swing` are re-expressed in them with identical verdicts (guard).

| Field | Contents | Used by |
|---|---|---|
| `modes` | allowed modes of the declared key | `validate_plan` (replaces "key must be major or minor") |
| `chord_menu` | allowed chord kinds and figures (`V7/x`, `bVI`, `Ger6`, `subV7`, modal moves), each with the handbook section that explains it | harmony validator (a chord outside the menu is named), the brief |
| `cadences`, `final`, `closing`, `open_`, `open_line_required` | cadence patterns (*Cadences*); whether a song needs an open line (blues and modal: no) | harmony validator, skeleton, score |
| `syncopation` | *Syncopation tolerance per style* | rhythm validator, plan feasibility, score |
| `harmonic_rhythm` | chords per bar (min, max), changes only on beats, score band | harmony validator (today "one or two per bar"), score (today band 0.5–2.0) |
| `form` | allowed templates, bars per line, pickups allowed, phrase types | plan validator, brief |
| `voice_leading` | leading tone rises, sevenths fall, parallels report/forbid, allowed non-chord-tone types | surface validator |
| `extensions`, `blue_notes`, `chord_scales` | as today, plus chord scales on or off | G3, surface |
| `texture`, `feel` | accompaniment texture name and feel (*Performance layer*) | renderer |
| `meters`, `meter_groups` | allowed meters and their groupings | plan, `Metre` |

**Form templates** (data): `twelve_bar_aab` (three 4-bar lines; degrees I7 IV7 I7 I7 | IV7 IV7 I7 I7 | V7 IV7 I7 I7,
with the common variants quick-IV and turnaround V7 in bar 12; lines 1 and 2 share a melody over different chords),
`aaba_32` (four 8-bar sections, the bridge may change key), `vamp_16_aabb` (16 bars, A A B B, held chords). A
template fixes bars per line and groups; it may allow a group to repeat its melody over new chords, which lifts the
"chords must match" rule for that pair (the blues AAB block, audit p3). Today's free plan is the `free` template.

**Phrase types**: period (A then A', exists) and sentence (1 + 1 + 2 bars: a a' b) as named group patterns the plan
can declare and the validator checks.

**Hypermeter**: `form.hypermeter` (2 or 4 bars); cadence arrivals should fall on a hypermetrically weak-to-strong
boundary (last bar of a group). A violation in a templated style, a score elsewhere.

**Tension curve**: a held-out descriptive score (partitura's spiral-array tension per bar, rises to the climax line
and falls). Your call: partitura is optional; when it is not installed the score is skipped and a test is skipped
with a reason. Not a constraint.

**The brief prints the menu.** `staged_run.style_limits` adds the style's chord menu as Roman figures with one-line
explanations, its cadence patterns, rhythm devices (pushes, named patterns, triplets, pickups), the form template and
the modes. Each style names its handbook sections; the new styles add *Blues*, *Jazz standard* and *Modal soul-jazz*
sections to the handbook (how their chords are built and resolve, written from the saved sources).

**New profiles** (data, in this slice; used by the acceptance songs):
- `blues`: key major with blue notes b3 b5 b7, chords I7 IV7 V7 as stable, `twelve_bar_aab`, cadences I7 arrival
  from V7 or IV7, no open line required, pushes allowed (eighth), shuffle feel, 12/8 or 4/4.
- `jazz_standard`: the whole chromatic menu (applied chains, subs, backdoor, mediants, mixture), ii–V–I cadences in
  major and minor, `aaba_32` with a bridge key change, chord scales on, pushes and anticipations, swing feel.
- `modal_soul_jazz` (Ruling: this name, descriptive and without an artist — Kirill's rule on names — if wrong, a
  rename): Dorian (and minor pentatonic melody), held modal chords with mediant and half-step moves, modal cadences,
  `vamp_16_aabb`, even eighths with sixteenth anticipations over the barline, sixteenth density allowed, riff texture.

### Acceptance tests (style and form)

- A blues AAB stanza passes plan and harmony (audit p3 `blues_aab_*`); the same stanza fails under common practice
  with today's messages.
- A 16-bar Dorian vamp passes plan, harmony (no PAC needed) and G3 (p3 `modal_*`, `scores_dorian_vamp`); a random
  chord salad still fails.
- An AABA 32 with a bridge in IV passes; the bridge modulation without declaration fails with the applied-target
  message.
- `style_regression` identical for `common_practice` and `electro_swing` after the re-expression.
- The brief for each new style contains its menu, cadence patterns and form (string tests, like the electro tests).

## Performance layer slice (about 4 days)

music21 has none of this. Ideas (not code) from MMA, Impro-Visor style files, Band-in-a-Box (GPL and commercial;
reading only).

### Interface

```python
# scripts/music_symbolic/patterns.py
def render(song, texture: str) -> tuple[list[PNote], list[DrumHit]]
    # song: the built Song (Spec with Metre per bar and chord readings); texture: a name from TEXTURES
TEXTURES = {"blues_shuffle": ..., "jazz_swing": ..., "soul_jazz_riff": ...}   # data: parts and patterns
def check_rules(song, notes, hits, texture) -> dict      # numbers per rule, like check_rules_electro

# scripts/music_symbolic/feel.py
@dataclass(frozen=True)
class Feel: kind: str; ratio: float | None = None; laid_back_ms: float = 0.0   # straight | swing | shuffle
def swing_ratio_for(bpm: float) -> float     # about 2:1 slow to near 1:1 fast (jazz-style report; swing_tempo.py)
def apply(feel: Feel, onset_q: Fraction, metre) -> float   # monotone, fixes beat boundaries
```

`patterns.render` iterates chord spans (`accomp.chord_spans`) and beat groups; every pattern is a function of
(chord reading, next chord reading, metre, bar index, hypermetric position, register range) → events.

### Patterns (each with its rules as numbers)

- **Walking bass**: quarter notes; beat 1 the chord's bass; beats 2–3 chord tones or chord-scale steps; beat 4 a
  chromatic or diatonic approach to the next chord's bass; range E1–C3. Rules: bass on beat 1 ≥ 90 %, beat 4 within
  two semitones of the next bass ≥ 80 %, range kept.
- **Boogie/shuffle bass** (blues): root–fifth–sixth–flat-seventh figure per chord, shuffled.
- **Comping**: rootless voicings (third, seventh, available tensions from the chord scale) in C3–C5, on the
  Charleston rhythm (beat 1 and the and of 2) or anticipating the next chord on the and of 4; never the melody's
  pitch class an octave or less above it (existing `clashes`). Rule: every written tension (b9, #11, 13 …) sounds in
  the comp; this replaces the nocturne window's dropped tensions for the new styles.
- **Riff/ostinato bass and piano**: a one- or two-bar figure in chord-relative degrees, translated onto each chord
  (motif transposition is translation); the style gives a default figure, a lead sheet may override it with a
  `riff:` line (your call: one optional field, written by the composer, our own figure, never quoted).
- **Kits**: backbeat (kick 1 and 3, snare 2 and 4, eighth hats), shuffle (swung hats, snare 2 and 4), jazz ride
  (spang-a-lang, hi-hat on 2 and 4), straight-eighth soul-jazz kit with ghost snares. `drums.py` gains synthetic
  snare, hat and ride voices next to kick and clap (your call: the guide's accompaniment is synthetic already).
- **Accents**: backbeat and comping accents as velocities; no other dynamics (deferred).

### Feel

`feel.apply` maps each onset and end inside its beat with a piecewise-linear, monotone map that fixes the beat
boundaries (2:1 sends the half-beat to two thirds), plus a constant laid-back offset. It is applied at score build
time to the vocal and every part, so the guide and the MIDI swing and ACE, which follows the guide's timing in cover
mode, hears it (backlog: plain ACE does not swing from the caption). Pushes stay pushes: the map is monotone.

Ruling: the existing `nocturne` and `electro_swing` textures are not ported to the pattern engine in this work and
render exactly as today; the engine serves the three new styles — the Umka v3 and electro-swing renders are the
guard, and porting them would change audio nobody asked to change — if wrong, two texture code paths live side by
side until a later port. Electro-swing's musical rebuild on the fundamentals (backlog) is a follow-up on top of this
engine, not part of these four slices.

### Acceptance tests (performance)

- Per pattern: its rules as numbers on a 12-bar blues, a ii–V–I chain and a Dorian vamp (all CPU, no audio).
- Feel: swung onsets measured in the written MIDI (2:1 at slow tempo); monotone; the downbeat never moves; a push
  survives swing.
- Tensions: `G7b9` and `F7#11` comping voicings contain Ab and B.
- Render smoke: one bar per texture through `sfizz` is out of the CPU suite (GPU-free but slow): a marked test that
  the gate step runs once per slice.

## Theory as algebra: glossary and property tests

The glossary from the comparison (*Glossary: device names as algebra*) moves into the handbook as a new section
*Theory as algebra*, after *How chords resolve*, and grows one column: the property test that checks it. Kirill
reviews the formulas; the code calls music21.

Property tests, in `tests/music_spec/test_theory_properties.py`, each stated as a formula and run against music21
over all 15 spelled major keys and their minors (your call: plain parametrisation, no new test dependency):

- Every mode is a translation of the Ionian window on the line of fifths (Lydian [0,6] … Locrian [-6,0]).
- An augmented sixth equals a dominant seventh mod 12 and differs from it in spelling (A6 = +10 fifths, m7 = −2).
- `V/x`: root = root(x) + 1 fifth, and the chord read in the key of x is V.
- Tritone substitution: subV7's third and seventh equal V7's seventh and third mod 12.
- Neapolitan: root = tonic − 5 fifths, bass on its third.
- Picardy: the final tonic's third is +4 fifths where the minor key's window holds −3.
- Transposition invariance: `analyse` of a progression transposed by any interval, in the transposed declared key,
  gives the same figures, kinds and targets (the group action); enharmonic respelling of key and chords likewise.
- `Metre`: the group starts partition the bar; `weight` is rank-equivalent to music21 `beatStrength` on the grid.
- Syncopation size = weight(stronger position crossed) − weight(onset) > 0 exactly when the note is held across it.
- Swing map: monotone, fixes 0 and 1, sends ½ to r/(1+r).

## Error handling

- Unreadable chord symbol, key or meter: `ValueError` with the symbol and the accepted forms, raised by `harmony` or
  `meter`; validators turn it into a violation line as today ("line 3: cannot read a chord symbol (…)").
- music21 exceptions never reach a caller: `harmony` and `meter` catch them and raise `ValueError` naming our input.
- A style that names an unknown mode, cadence pattern, template or texture fails at import (a test loads every
  profile).
- A texture asked for a meter it does not support raises naming both (as `electro_swing` does for non-4/4).
- Sidecar and ABC disagreeing (keys, groups, timing): G0 names the first disagreement.
- Cost: music21 is imported lazily inside `harmony` and `meter`; `ChordReading`s are cached per (symbol, key, next
  symbol, style) and `Metre`s per (signature, groups), so `rhythm_feasible`'s search stays a table lookup.

## Testing

- **Command, only this**: `/home/newub/w/vamp-interface/.venv-music/bin/python -I -m pytest tests/music_spec tests/music_symbolic tests/ace_cover -q`
  (baseline 515 passed, 53 s). Targeted runs during a slice use the same interpreter with a narrower path; the full
  command runs at each slice's gate.
- **music21 in `.venv-music`**: already installed at 10.5.2 (checked 2026-12-21). To recreate or pin:
  `uv pip install --python /home/newub/w/vamp-interface/.venv-music/bin/python music21==10.5.2`. The first commit
  records the pin in `docs/archive-locations.md` next to the `.venv-music` paragraph and adds
  `tests/music_spec/test_theory_env.py`, which fails with that command in its message if the version differs (the
  probes' results are for 10.5.2). partitura is not installed by default; the tension score's test skips without it.
- **TDD per slice**, fresh implementer and fresh reviewer per slice (outline). Fixtures reuse the probe cases in
  `exp_output/composer_fundamentals/probes/` (p1–p3) and `exp_output/music_frameworks/probes/p1`, copied into the
  tests as literal cases (the probes stay read-only records).
- **Annotated corpus (harmony).** A small When in Rome subset (RomanText analyses of tonal pieces with applied
  chords, mixture and augmented sixths; about 20 files) under `tests/fixtures/when_in_rome/` with its CC BY-SA 4.0
  licence and a source card; fetched with `scripts/research/save_source.py` into
  `docs/research/sources/2026-12-21-music-frameworks/` (raw plus card), then copied. Test: our kind and target agree
  with the human label on applied chords, mixture and augmented sixths at a rate measured on first run and pinned as a
  floor (your call: measure, then pin; report the number in the score-change report). Ruling: the subset lives in
  `tests/fixtures/`, is never imported by `scripts/`, and the songfirst port must not copy it — CC BY-SA would bind
  a shipped package — if wrong, the port needs a licence review.
- **Round-trip analysis**: the existing `to_musicxml.check_roundtrip` grows key (declared, per section), meter (with
  groups) and chord readings: export, re-import with music21, compare with what the spec declared.
- **Guard (regression first)**: before any theory change, `style_regression.ARTIFACT_ROOTS` gains
  `exp_output/electro_swing/acceptance/staged` and its draft list gains `exp_output/electro_swing/acceptance/drafts`;
  the snapshot is rewritten once in that commit with no code change (so it records today's verdicts). After that, the
  snapshot test stays strict.
- **Score-change report.** `style_regression.py --diff` (new flag) prints every changed verdict and number against
  the snapshot. A commit that rewrites the snapshot must add the diff and one justification line per change to
  `docs/research/2026-12-2x-composer-fundamentals-score-changes.md` (dated when first written; a section per slice).
  The reviewer checks that every changed entry has a line. Expected changes, so surprises stand out: G3 numbers can
  only rise (the in-context set grows); the cadence score rises where a draft ends on a held tonic or a Picardy third;
  no stage verdict of a v3 "f" set or an electro-swing set changes; the plan-stage counts of the pre-fix v3 sets
  stay as recorded.

## Migration of existing drafts and artifacts

Nothing is rewritten. A draft or artifact set without the new fields reads exactly as before: key major or minor
from `K:` or `plan.key`, meter groups music21's defaults (4/4 in two halves, 6/8 and 12/8 compound), timing from the
ABC, style `common_practice` unless named. `plan.key` accepts the new forms (`F dorian`) in addition to the old.
`Spec.tonic` and `Spec.minor` callers move to `Spec.key_at(t)`; `Spec.metric_weight` keeps its signature.
`staged` keeps re-exporting the names callers import, except `METERS`: its uses in `staged.validate_plan`,
`staged_run` (the plan brief's meter list) and `tests/music_spec/test_styles.py` move to `Style.meters` plus
`Metre.bar_quarters`, and that test is updated in the same commit (listed in the score-change report as a test
change, not a score change).

## Process fix

Written in two places, in the first commit of the build:
- The handbook gains a section *Reference models and review* (after *Stage 6*): before writing a theory rule, name
  the library that models the concept (music21 for harmony and meter) and test the rule against it and, for harmony,
  against the annotated corpus; never hand-roll what the design's "use X" line names. *Stage 6* gets a checklist line
  pointing to it.
- The same section holds the **review brief** for theory code, which every reviewer brief in the plan quotes: "List
  every 'use X' line in the design. For each, find the code that implements that concept and say whether it calls X.
  A hand-rolled table, parser or weight function for a concept the design assigns to a library is a High finding."
  Your call: no separate brief file; the handbook is already the source of the stage briefs.

## Acceptance songs (GPU-gated, after the four slices)

Each: composed through the staged run in its style (stages by Kimi, per the house rule), passes every stage and gate,
renders with its texture and feel, gets a guide, is covered by ACE, and goes into a blind listening pack.
Order: blues first (smallest harmony; tests AAB form, dominant-seventh tonic, blue notes, shuffle), jazz_standard
second (the full chromatic set, walking bass, comping, swing), modal soul-jazz Umka last (the goal: Dorian, held modal
chords, riff, even-eighth anticipations, 16-bar A A B B, vocal throughout, our own melody, riff, chords and lyrics, no
quotation; no artist name in filenames, captions or tags).

**Lyrics (builder check).** Ruling: all three songs are Russian first; English only after the Russian take passes
listening — Kirill sends Russian for now ("For now assume I only send Russian"), and doing both doubles the guide,
cover and listening work — if wrong, English is a second run of the same staged pipeline. The modal Umka song adapts
the v3 Russian lyrics into its 16-bar A A B B shape; blues (12-bar A A B lines) and jazz_standard (four 8-bar
sections, A A B A) get new short lyrics about Umka written by the staged run's lyric stage. Each song has a lyric
task with a review step, and Kirill sees the lyrics before any GPU run (his call to change them). Songs are about Umka
only; no other named people. The guide and cover runs wait for the GPU (the no-voice
spike and the Russian guide-singer arms run alongside); everything up to the symbolic render is CPU.

## Deferred

- Voice types and duets (audit row 20); dynamics beyond accents (row 19).
- A `pop` profile with pushes for common-practice harmony; reggae and Latin textures (skank, one-drop, clave) —
  tresillo exists only as a named syncopation pattern.
- Per-language syncopated text-setting tolerance beyond the shared weights (audit slice 9: secondary stress,
  function words, melisma share, rhyme on strong beats); rap flow.
- Motif operations as validators (sequence, inversion, retrograde); they appear only as the riff's translation.
- Meter changes inside a section (meter per section is supported through bars; per-bar changes in the plan are not).
- Porting `nocturne` and `electro_swing` to the pattern engine; electro-swing's musical rebuild.
- Tension curves as a constraint; hypermeter as a gate outside templated styles.
- Quarter-tones (music21 has `microtone`; the rest of the pipeline does not).
- The songfirst port (Phase B), without the corpus fixture and without anything Umka.

## Open items

Rulings made in this design (each in its section):
- The lead-sheet chord grammar stays ours, emitting spelled music21 chords; music21 never parses symbol strings. Confirmed by Kirill 2026-12-21: "If ours is better then keep it and build around it".
- Modes, beat groupings and exact tuplet timing travel in the sidecar; the ABC carries the nearest native form.
- Metre weights stay on our five-level scale, rank-equivalent to music21's `beatStrength`.
- `common_practice` keeps no pushes; pushes come with the new profiles.
- Outer-voice parallels are a reported score, a violation only where a style forbids them.
- Modulation only where declared; no cadence-confirmed key detection.
- ACE's time-signature field gets the number of beat groups when it is 2, 3, 4 or 6, else "4", and the caption names
  the meter (the five old meters map as 2, 3, 4, 6 and 12/8 → 4).
- The guard is "verdicts unchanged or listed with a reason in the score-change report", checked by the strict
  snapshot test plus the reviewer.
- Only the live cover driver and `run_ace.py` change; old spike copies keep "4".
- `nocturne` and `electro_swing` textures are not ported; electro-swing's rebuild is a follow-up.
- The When in Rome subset lives in `tests/fixtures/` only.
- The modal style is named `modal_soul_jazz`.
- A style menu's declared reading takes precedence over the general rules, except applied figures (builder check).
- Acceptance songs are Russian first, English after; modal Umka adapts the v3 lyrics, blues and jazz_standard get new
  Umka lyrics; Kirill sees them before the GPU runs (builder check).

Your calls (minor, recorded in their sections): `Chord.triad` kept as a report label; `ks_key` kept for the held-out
key drift with a mode-collection reference; glossary in the handbook, no `GLOSSARY.md`; triplets written, not
searched; partitura optional; `riff:` override field; synthetic snare/hat/ride; property tests without a new
dependency; corpus agreement floor measured then pinned; review brief inside the handbook.
