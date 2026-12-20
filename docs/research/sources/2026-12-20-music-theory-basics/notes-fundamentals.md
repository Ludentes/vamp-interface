# How music is written: the fundamentals (structured notes)

Written 2026-12-20 from the saved sources in `text/` only (nothing fetched). Every claim carries the slug of the file it comes from in brackets. Text marked **[inference]** is my own reasoning, not a source claim. Text marked **[general knowledge]** fills a gap where the relevant chapter was not saved; treat it as unverified against this archive.

Source slugs (full URLs in `cards/`):

| slug | source |
|---|---|
| omt2-1-01 … omt2-1-19 | *Open Music Theory 2e* (Gotham et al., LibreTexts), chapter 1 "Fundamentals", sections 1.1, 1.5, 1.8, 1.9, 1.12, 1.13, 1.14, 1.15, 1.16, 1.19 |
| wiki-* | English Wikipedia articles: Musical notation, Interval, Scale, Major scale, Minor scale, Diatonic scale, Octave, Pitch class, Metre, Beat, Syncopation, Key, Circle of fifths (and one line from Cadence) |

Gaps in the archive: OMT 1.2–1.4 (clefs, keyboard, grand staff), 1.10 (compound meter), 1.17 (seventh chords) and 1.18 (inversion and figured bass) were not saved. Those topics are covered here from the Wikipedia pages and from passing mentions in the other OMT sections. Some OMT tables and inline formulas (e.g. scale-degree carets, consonance tables) were images or LaTeX and did not survive text extraction.

## Why notation exists at all

- Notation is a translation of sound into symbols, and like any translation it has to choose what to keep: "no system of notation could capture every aspect of sound in full detail and still be useful" [omt2-1-01].
- Western staff notation is one system among many, chosen by social context ("milieu") [omt2-1-01]. Others in current use: guitar tablature, the Nashville Number System in country music, the "piano roll" of sequencers [wiki-musical-notation].
- A **lead sheet** records only melody, lyrics and harmony: one staff with chord symbols above and lyrics below, "the essential elements of a popular song without specifying how the song should be arranged" [wiki-musical-notation]. **[inference]** This is the closest traditional analogue to a song spec for a generator.

## Pitch, octave, and the 12 notes

**Pitch** is the perceived highness or lowness of a sound; faster vibration (higher frequency) is heard as higher pitch [wiki-key-music].

**Octave.** Two notes an octave apart have frequencies in a 2:1 ratio (A 440 Hz, the A above is 880 Hz, the A below 220 Hz) [wiki-octave]. Perception is logarithmic: the *ratio* between frequencies, not their difference, determines how far apart they sound [wiki-key-music]. Notes an octave apart sound "the same, only higher", so they get the same letter name; this is **octave equivalence**, called "the basic miracle of music" and found in most musical systems [wiki-octave].

**Pitch class.** All notes that are a whole number of octaves apart form one pitch class: "the pitch class C stands for all possible Cs, in whatever octave" [wiki-pitch-class]. Psychologists call the shared quality *chroma* (as opposed to *height*) [wiki-pitch-class].

**The 12 notes.** Western music divides the octave into 12 pitch classes [wiki-key-music]. Seven are "natural" and have letter names A B C D E F G (the white keys of a piano); the other five are the black keys, named with sharps or flats [wiki-key-music, omt2-1-05].

**Half step and whole step.**
- A **half step** (semitone) is the smallest interval in Western notation: on a piano, the very next key, black or white [omt2-1-05].
- A **whole step** (whole tone) is two half steps [omt2-1-05].
- Two white-key pairs have no black key between them, E–F and B–C, so those are half steps; all other adjacent white keys are whole steps [omt2-1-05].
- In standard tuning (12-tone equal temperament) all 12 semitones are the same size, so a whole tone is exactly two semitones and the octave is 12 semitones [wiki-major-scale].

**Accidentals.** Sharp (♯) raises a note a half step; flat (♭) lowers it a half step; natural (♮) cancels an earlier sharp or flat; double sharp and double flat move a whole step [omt2-1-05, wiki-musical-notation]. Accidentals are written to the left of the note [omt2-1-05].

**Enharmonic equivalence.** One key, several spellings: C♯ = D♭; F = E♯; D = C𝄪 = E𝄫 [omt2-1-05]. Which spelling is "right" depends on the key and the musical role (see *Intervals*).

**Naming octaves.** Scientific pitch notation adds an octave number: middle C is **C4**, the C above is C5 [wiki-octave]. MIDI note numbers for the Cs run 0, 12, 24, 36, 48, **60 (C4)**, 72, … [wiki-octave]. **[inference]** So MIDI number mod 12 is the pitch class, with C = 0.

**Integer notation.** Pitch classes can be numbered 0–11 (C = 0, C♯ = 1 … B = 11) with arithmetic mod 12 [wiki-pitch-class]. This is an analytical tool, mainly for atonal music, not a performance notation; it deliberately erases spelling (B♯, C and D𝄫 are all 0) [wiki-pitch-class].

The 12 pitch classes, as an example:

```
0  1      2  3      4  5  6      7  8      9  10     11
C  C♯/D♭  D  D♯/E♭  E  F  F♯/G♭  G  G♯/A♭  A  A♯/B♭  B
```

## The staff, clefs and ledger lines

- The **staff** (British: stave) is five horizontal lines. Noteheads sit on lines or in spaces; notes beyond the staff use short **ledger lines**. Read left to right; vertical position = pitch, notehead shape/stem/flags = duration [wiki-musical-notation].
- A **clef** at the start fixes which line is which pitch [wiki-musical-notation]:
  - **Treble (G) clef**: its curl marks the second line from the bottom as the G above middle C (G4). Bottom line is E, the space above it F, the next line G [wiki-key-music].
  - **Bass (F) clef**: marks the second line from the top as the F below middle C (F3).
  - Alto and tenor (C) clefs mark middle C; used by viola, cello, bassoon, trombone [wiki-musical-notation].
  - Piano and organ use treble and bass together [wiki-musical-notation]. **[general knowledge]** That pair, braced, is the *grand staff*, with middle C on a ledger line between the two staves (OMT 1.4 not saved).
- Order at the start of a line: **clef, key signature, time signature** ("alphabetical: clef, key, time") [omt2-1-12, wiki-musical-notation].
- Tempo words (andante) and dynamics (forte) are written above or below the staff [wiki-musical-notation].
- A full **score** stacks every instrument's staff; each player reads a **part** [wiki-musical-notation].

## Durations: note values, rests, dots, ties

**Note values** are relative, each half the one before, like slicing a pizza [omt2-1-08]:

| American name | British name | appearance | relative length |
|---|---|---|---|
| whole note | semibreve | hollow oval, no stem | 1 |
| half note | minim | hollow oval + stem | 1/2 |
| quarter note | crotchet | filled oval + stem | 1/4 |
| eighth note | quaver | + one flag | 1/8 |
| sixteenth note | semiquaver | + two flags | 1/16 |

- Three ways to halve a value: add a stem, fill the notehead, add a flag. Each extra flag halves again [omt2-1-08]. A rare double whole note (breve) = 2 whole notes [omt2-1-08].
- **Beams** replace flags and group notes *by beat*, so beaming changes with the time signature; in vocal music beams sometimes join only notes sung on one syllable [omt2-1-09].
- **Rests** are silences; every note value has a matching rest. A whole rest hangs below a line, a half rest sits on top of one [omt2-1-08]. A multi-measure rest shows several empty bars at once [omt2-1-09].
- **Dot**: adds half the value. Dotted quarter = 3 eighths; dotted half = 3 quarters. A second dot adds half of the first dot (double-dotted = 1¾) [omt2-1-08].
- **Tie**: a curve joining two notes *of the same pitch*; the second is not re-struck, durations add. Half tied to quarter = held 3 beats = dotted half. Ties are never used on rests [omt2-1-08]. Ties are how a note is held across a bar line, and can also make the beat visible inside a bar [omt2-1-09].
- A **slur** looks like a tie but joins *different* pitches and means "connected, smoothly" [omt2-1-08].

## Beat, meter, time signatures

**Beat**: "a pulse in music that regularly recurs", what you tap along to [omt2-1-09]. Wikipedia adds that in popular use "beat" can also mean tempo, meter, groove [wiki-beat-music].

**Meter**: "a regular, recurring pattern of strong and weak beats", shown by the time signature, though "meter is not simply a matter of notation": it is perceived and anticipated by the listener, and metric onsets need not even be sounded [wiki-metre-music]. Meter requires some pulses to be accented relative to others [wiki-metre-music].

**Grouping** [omt2-1-09, wiki-metre-music]:
- **Duple** = beats in groups of 2, **triple** = 3, **quadruple** = 4. Quadruple can feel like two duples and is often hard to tell apart by ear [omt2-1-09].
- **Simple** meter: each beat divides into 2 (then 4). **Compound** meter: each beat divides into 3 [omt2-1-09, wiki-metre-music].
- Compound examples: 6/8 = compound duple (2 beats, each 3 eighths), 9/8 compound triple, 12/8 compound quadruple. Compound time is associated with a "lilting", dancelike feel [wiki-metre-music].
- Irregular/additive meters exist, e.g. 5 = 2+3 or 3+2, Balkan 2+2+3 [wiki-metre-music].

**Measures and bar lines.** Bar lines split music into **measures** (bars); each measure holds one beat group [omt2-1-09].

**Time signature** (simple meters) [omt2-1-09]:
- Top number = beats per measure (2, 3 or 4); bottom number = which note value gets the beat (2 = half, 4 = quarter, 8 = eighth).
- It is not a fraction.
- 4/4 = "common time" (C), 2/2 = "cut time".
- Examples: 4/4 four quarter-note beats; 3/4 three (waltz, minuet); 2/4 two (march) [omt2-1-09, wiki-musical-notation].

**Strong and weak beats.**
- **Downbeat** = beat 1, conducted downward, feels heaviest; **upbeat** = last beat of the bar, feels anticipatory [omt2-1-09, wiki-beat-music].
- In 4/4: beat 1 is the strongest accent "and the likeliest place for a chord change", beat 3 next strongest ("on" beats); 2 and 4 weaker ("off-beats"); subdivisions between beats ("and") weaker still [wiki-beat-music].
- **Hypermeter**: the same strong/weak alternation repeats one level up, where whole bars act as beats; four-bar hypermeasures are the prototype in country music, and two- and four-bar groupings are common [wiki-metre-music].

**Counting** in 4/4: "1 2 3 4"; eighths "1 & 2 & …"; sixteenths "1 e & a" [omt2-1-09].

**Anacrusis (pickup)**: notes before the first full bar, counted as the end of an imaginary bar; the last bar is then shortened by the same amount [omt2-1-09, wiki-beat-music]. The term comes from poetry, meaning unstressed syllables before a line's first stress [wiki-beat-music].

**Syncopation**: "a placement of rhythmic stresses or accents where they wouldn't normally occur", a deliberate disruption of the strong/weak pattern, usually by stressing an off-beat or a note between beats [wiki-syncopation]. Forms:
- holding a note from a weak beat over a strong one (suspension),
- accenting the "and" (off-beat syncopation),
- arriving slightly early or late ("before-the-beat"),
- rests on the downbeat,
- a strong harmony on a weak beat [wiki-syncopation].
- Dense rhythms are not automatically syncopated; what counts is whether the listener's sense of the downbeat shifts [wiki-syncopation].
- Example: "I can't get no" in *Satisfaction* is a plain trochee pattern shifted by backbeat and before-the-beat transformations [wiki-syncopation].
- **Backbeat**: accents on 2 and 4 in 4/4 (the snare in rock/R&B) [wiki-beat-music].

## Scales

**Scale**: "any consecutive series of notes that form a progression between one note and its octave"; from Latin *scala*, "ladder"; each scale is defined by its step pattern plus its first note, the **tonic** [wiki-scale-music]. OMT's shorter definition: "an ordered collection of half and whole steps" [omt2-1-12]. Most Western scales have 7 notes and repeat at the octave; other sizes exist (5-note pentatonic, 6-note whole-tone, 12-note chromatic) [wiki-scale-music].

### Major

- Pattern **W W H W W W H** [omt2-1-12, wiki-major-scale].
- **C major = C D E F G A B C**, the only major scale with no sharps or flats (all white keys) [wiki-major-scale]. Half steps fall E–F (3→4) and B–C (7→8) [wiki-diatonic-scale].
- Can be seen as two identical 4-note groups (W W H) joined by a whole step [wiki-major-scale].
- Named by its first/last note including any accidental: B♭ major is not B major [omt2-1-12].
- Example on another tonic: **A major = A B C♯ D E F♯ G♯ A** [wiki-key-music]; **D major** has F♯ and C♯ [omt2-1-16].

### Minor: one key, three forms

- A minor scale's 3rd is a half step lower than the major scale on the same note [omt2-1-13]. Wikipedia's definition: a scale with a minor third over its tonic [wiki-minor-scale].
- **Natural minor**: W H W W H W W; same as the Aeolian mode. A natural minor = A B C D E F G A, all white keys [omt2-1-13, wiki-minor-scale]. Compared with major on the same tonic: 3, 6 and 7 are lowered [omt2-1-13].
- **Harmonic minor**: natural minor with a raised 7th: W H W W H (3 half steps) H. A harmonic minor = A B C D E F **G♯** A. It restores the **leading tone**, but creates an awkward augmented second (F–G♯) between degrees 6 and 7 [omt2-1-13, wiki-minor-scale].
- **Melodic minor**: ascending, raise both 6 and 7 (A B C D E **F♯ G♯** A, W H W W W W H); descending, return to natural minor [omt2-1-13, wiki-minor-scale]. It exists to avoid that augmented second while keeping the pull to the tonic [wiki-minor-scale].
- Why it matters: natural minor lacks the half step 7→8 that gives the major scale its sense of closure; harmonic minor "creates the sense of closure that is absent" [omt2-1-13]. Without a leading tone, "composing a satisfactory cadence" in minor was difficult, which is why the two variants arose [wiki-minor-scale].
- Musicians don't say a piece is "in harmonic minor": it is just "in A minor", and the three forms are flavours used as needed [omt2-1-13]. The key signature follows natural minor; the raised 6/7 are written as accidentals [omt2-1-13, wiki-minor-scale].

### Modes

The seven **diatonic modes** use the same step pattern started from a different note, i.e. each white-key note as a "home" [wiki-diatonic-scale, omt2-1-14]. OMT orders them by "brightness": bright modes contain the major 3rd (mi), dark ones the minor 3rd (me) [omt2-1-14]:

| mode | pattern | compared with | on C | feel |
|---|---|---|---|---|
| Lydian | W W W H W W H | major with raised 4 | C D E F♯ G A B | brightest |
| Ionian | W W H W W W H | = major | C D E F G A B | bright |
| Mixolydian | W W H W W H W | major with lowered 7 | C D E F G A B♭ | bright |
| Dorian | W H W W W H W | natural minor with raised 6 | C D E♭ F G A B♭ | dark |
| Aeolian | W H W W H W W | = natural minor | C D E♭ F G A♭ B♭ | dark |
| Phrygian | H W W W H W W | natural minor with lowered 2 | C D♭ E♭ F G A♭ B♭ | darker |
| Locrian | H W W H W W W | natural minor with lowered 2 and 5 | C D♭ E♭ F G♭ A♭ B♭ | darkest |

(Patterns from [omt2-1-14]; the Lydian pattern itself was lost in text extraction, only the "raised 4" label survived, so its row is **[general knowledge]** consistent with that label. The "on C" spellings are **[inference]** from the patterns.)

- The B-based mode (Locrian) has no perfect fifth above its tonic (B–F is diminished), which is probably why medieval practice avoided it [wiki-diatonic-scale].
- Dorian and Phrygian are often treated as minor scales in jazz and rock [wiki-minor-scale].

### Chromatic "scale"

All 12 half steps in a row. OMT puts "scale" in quotes because it has no pattern of whole and half steps, and calls it the *chromatic collection*. Usually spelled with sharps going up and flats going down [omt2-1-14].

### Diatonic

- A **diatonic** scale has 7 notes: 5 whole steps and 2 half steps, with the half steps as far apart as possible [wiki-diatonic-scale].
- Its 7 notes are a chain of six perfect fifths: F–C–G–D–A–E–B gives C major [wiki-diatonic-scale].
- In a key, the 7 scale notes are **diatonic** and the other 5 are **chromatic**; chromatic notes are allowed but rarer [wiki-key-music, wiki-major-scale].

## Scale degrees and their names

Each note of the scale has a number (written with a caret, 1̂–7̂), a solfège syllable, and a name [omt2-1-12, wiki-major-scale]:

| degree | solfège (major) | name | in C major | in A minor |
|---|---|---|---|---|
| 1̂ | do | **tonic** | C | A |
| 2̂ | re | **supertonic** | D | B |
| 3̂ | mi (minor: me) | **mediant** | E | C |
| 4̂ | fa | **subdominant** | F | D |
| 5̂ | sol | **dominant** | G | E |
| 6̂ | la (minor: le) | **submediant** | A | F |
| 7̂ | ti (minor: te) | **leading tone** (half step below tonic) / **subtonic** (whole step below) | B | G♯ (leading tone) or G (subtonic) |

Where the names come from [omt2-1-12, omt2-1-13]:
- **Dominant**: from medieval theory, the importance of the fifth above the tonic.
- **Mediant**: "middle", halfway between tonic and dominant.
- **Supertonic**: "above" the tonic, a step up.
- The "sub-" names mirror these *below* the tonic: the **subdominant** is a fifth *below* the tonic (F is a fifth under C), the **submediant** a third below.
- **Leading tone**: "leading" toward the tonic, a half step below it. In minor, the unraised 7th (a whole step below) is called the **subtonic**. Ascending melodic minor uses the leading tone, descending uses the subtonic [omt2-1-13].

**Movable do**: do is whatever the tonic is; **fixed do**: do is always C [omt2-1-12].

## Keys and key signatures

**Key**: "the most common pitches and the center of tonal stability" in a piece [wiki-key-music]. A key is a **tonic** (a letter, maybe with ♯/♭) plus a **mode** (major or minor; "the key of C" means C major). 12 tonics × 2 modes = 24 keys [wiki-key-music]. The tonic is the pitch the piece is "oriented around and almost always conclude[s] with" [wiki-key-music]. Not all music has a clear key [wiki-key-music].

**Key signature.**
- The sharps or flats written after the clef, applying to that letter in every octave for the whole piece unless cancelled [omt2-1-12, wiki-musical-notation].
- It saves writing the scale's accidentals on every note [wiki-key-music].
- **It does not name the tonic**: each signature fits one major key and its relative minor [wiki-key-music, omt2-1-13].
- Practical tie-breaker: pieces often start and end on the tonic, so look at the first and last bass and melody notes. Example: four flats could be A♭ major or F minor; a song opening on F in voice and bass is probably F minor [omt2-1-13].

**Order of sharps**: F C G D A E B ("Fat Cats Go Down Alleys to Eat Birds"). **Order of flats**: the reverse, B E A D G C F [omt2-1-12, wiki-key-music]. Shortcuts [omt2-1-12]:
- In a sharp signature, the last sharp is a half step below the major tonic: 1♯ (F♯) gives G major.
- In a flat signature, the second-to-last flat is the major tonic: B♭ E♭ A♭ gives E♭ major.
- Memorize C major (nothing) and F major (one flat, B♭).
- C♯ major = all 7 sharps, C♭ major = all 7 flats.

| sharps | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| major | C | G | D | A | E | B | F♯ | C♯ |
| relative minor | a | e | b | f♯ | c♯ | g♯ | d♯ | a♯ |

| flats | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| major | F | B♭ | E♭ | A♭ | D♭ | G♭ | C♭ |
| relative minor | d | g | c | f | b♭ | e♭ | a♭ |

(Major rows from [omt2-1-12]; minor rows **[inference]** by the "3 half steps down" rule from [omt2-1-13].)

**Relative vs parallel** [omt2-1-13, wiki-key-music]:
- **Relative** keys share a key signature (same 7 notes, different tonic). C major ↔ A minor. The minor tonic is 3 half steps below the major tonic, i.e. the 6th degree of the major scale. Spell it with the matching signature: D♭ major's relative is B♭ minor, not A♯ minor.
- **Parallel** keys share a tonic. C major ↔ C minor. They differ by three notes (E/E♭, A/A♭, B/B♭) and sit three steps apart on the circle of fifths.

## Circle of fifths

- The 12 pitch classes arranged by perfect fifths: C G D A E B (=C♭) F♯ (=G♭) C♯ (=D♭) A♭ E♭ B♭ F, then back to C [wiki-circle-of-fifths]. Counterclockwise it is a circle of fourths [wiki-circle-of-fifths].
- C at the top. Clockwise each key adds one sharp; counterclockwise each adds one flat. The three keys at the bottom can be spelled either way (B = C♭, F♯ = G♭, C♯ = D♭) [omt2-1-12, wiki-circle-of-fifths].
- Minor keys sit inside, next to their relative majors [omt2-1-13, wiki-key-music].
- **Neighbours share 6 of 7 notes**, so the closest relatives of a key are its neighbours plus its relative minor/major. These are the easiest keys to move (**modulate**) to [wiki-key-music, wiki-circle-of-fifths]. Example: a major-key piece typically modulates to the dominant key a fifth up [wiki-scale-music].
- Chord progressions often move by roots a fifth apart. The descending-fifths path ii → V → I leads *toward* the tonic, while IV leads away from it. Goldman judges I–ii–V–I more final than I–IV–I [wiki-circle-of-fifths].
- Tuning footnote: twelve pure 3:2 fifths overshoot seven octaves by about 23.5 cents (the Pythagorean comma). Equal temperament narrows every fifth by about 2 cents so the circle closes [wiki-circle-of-fifths].

## Intervals

**Interval** = distance between two notes. **Melodic** if sounded one after the other, **harmonic** if together [omt2-1-15].

**Size** (generic) = count of letter names/staff positions, counting both ends: C→E = 3rd; same note = unison (not "first"); 8 = octave. Accidentals don't change size: C–E♭ and C–E♯ are both thirds [omt2-1-15].

**Quality** makes it specific [omt2-1-15]:
- Unisons, 4ths, 5ths, octaves can be **perfect**.
- 2nds, 3rds, 6ths, 7ths are **major** or **minor**.
- **Augmented** = a half step larger than perfect or major. **Diminished** = a half step smaller than perfect or minor. Major made a half step smaller becomes minor.
- "Perfect" historically meant perfectly consonant [wiki-interval-music].
- OMT's method: treat the bottom note as a major-scale tonic. If the top note is in that scale, the interval is perfect (1, 4, 5, 8) or major (2, 3, 6, 7); otherwise adjust. Example: F–C is a P5 because C is in F major; E♭–C♭ is a minor 6th because E♭ major has C♮ [omt2-1-15].
- White-key shortcut [omt2-1-15]:
  - All seconds are major except E–F and B–C.
  - Thirds are minor except C–E, F–A and G–B (major).
  - Fourths are perfect except F–B (augmented, the **tritone**).

| semitones | interval(s) | example from C |
|---|---|---|
| 0 | P1 unison | C–C |
| 1 | m2 (half step) | C–D♭ |
| 2 | M2 (whole step) | C–D |
| 3 | m3 | C–E♭ |
| 4 | M3 | C–E |
| 5 | P4 | C–F |
| 6 | A4 / d5 (tritone) | C–F♯ / C–G♭ |
| 7 | P5 | C–G |
| 8 | m6 (= A5) | C–A♭ |
| 9 | M6 | C–A |
| 10 | m7 | C–B♭ |
| 11 | M7 | C–B |
| 12 | P8 octave | C–C |

(Semitone/name pairs from OMT's enharmonic chart [omt2-1-15]; examples **[inference]**.) Same number of semitones, different name = enharmonically equivalent intervals (A4 = d5 = 6) [omt2-1-15].

**Compound** intervals exceed an octave: add 7 (3rd → 10th, 5th → 12th); quality unchanged [omt2-1-15].

**Inversion** (flip the two notes) [omt2-1-15, wiki-interval-music]:
- The sizes add to 9: 3rd ↔ 6th, 2nd ↔ 7th, 4th ↔ 5th.
- Perfect stays perfect, major ↔ minor, augmented ↔ diminished.
- Example: C–E (M3) flips to E–C (m6).

**Steps and skips**: a melodic move to the adjacent scale note (m2 or M2) is a **step** (conjunct motion). A 3rd or more is a **skip/leap** (disjunct). A melody that moves mostly by step is "stepwise/conjunct" [wiki-interval-music].

**Consonance and dissonance**: consonant intervals sound stable, "as if they do not need to resolve"; dissonant ones sound unstable and want to resolve [omt2-1-15, wiki-interval-music]. The classification "has varied with milieu" [omt2-1-15]:
- In 15th–16th-century practice, P5, P8 and major/minor 3rds and 6ths were consonant; everything else was dissonant, including the P4 (except between upper voices) [wiki-interval-music].
- In common-practice music some formerly dissonant intervals, like the minor 7th, became acceptable in context [wiki-interval-music].
- Helmholtz explained dissonance as "beats" between overtones [wiki-interval-music].

## Chords: triads, seventh chords, Roman numerals, inversions

**Chord** = three or more pitch classes sounding together [omt2-1-16].

### Triads

A **triad** is three notes stackable in thirds; written compactly they sit on three adjacent lines or three adjacent spaces ("snowperson") [omt2-1-16]. From the bottom of that stack: **root**, **third**, **fifth** [omt2-1-16].

| quality | 3rd above root | 5th above root | C example | symbol (OMT) | symbol (common) |
|---|---|---|---|---|---|
| major | M3 | P5 | C E G | C | C |
| minor | m3 | P5 | C E♭ G | Cmi | Cm |
| diminished | m3 | d5 | C E♭ G♭ | C° | C°, Cdim |
| augmented | M3 | A5 | C E G♯ | C+ | C+, Caug |

([omt2-1-16]; the "common" column from the "Dm, Em, Am, B°" symbols in [wiki-major-scale].) OMT's suggested listening labels: major "happy", minor "sad", diminished "scary", augmented "mystical". It offers these as learning aids ("you might think of"), not facts [omt2-1-16]. Doubling notes or spreading them over octaves doesn't change the triad's identity [omt2-1-16].

### Triads in a key, with Roman numerals

The Roman numeral is the scale degree of the root. **Upper case = major, lower case = minor, ° = diminished, + = augmented** [omt2-1-19, wiki-major-scale].

**Major key (C major)** [omt2-1-19, wiki-major-scale]:

| I | ii | iii | IV | V | vi | vii° |
|---|---|---|---|---|---|---|
| C | Dm | Em | F | G | Am | B° |
| major | minor | minor | major | major | minor | dim |

So in any major key the three **major** chords are **I, IV, V**, the three **minor** chords are **ii, iii, vi**, and **vii°** is diminished [omt2-1-19].

**Minor key (A minor)** [omt2-1-19]:

| i | ii° | III | iv | v or **V** | VI | VII or **vii°** |
|---|---|---|---|---|---|---|
| Am | B° | C | Dm | Em or **E** | F | G or **G♯°** |

The bold versions use the raised 7th (G♯, the leading tone, from harmonic/melodic minor). That is why the dominant chord in minor is normally major (**V**) [omt2-1-19]. Natural minor gives a minor tonic, subdominant and dominant (Am, Dm, Em), and without the leading tone "a satisfactory cadence" is hard [wiki-minor-scale].

Number systems are useful because they are key-independent [wiki-key-music]:
- The **Nashville Number System** uses Arabic numbers: in F, 1 = F and 5 = C.
- Named progressions travel across keys: blues 1–4–1–5–4–1, "doo-wop" 1–6–4–5.

### Seventh chords

**[general knowledge]** A seventh chord is a triad plus a 7th above the root, four notes (OMT 1.17 not saved; the qualities below are from the saved sources).

C major, Roman numerals and symbols [omt2-1-19, wiki-major-scale]:

| chord | Roman | quality |
|---|---|---|
| Cmaj7 | I7 (Wikipedia: IM7) | major seventh |
| Dm7 | ii7 | minor seventh |
| Em7 | iii7 | minor seventh |
| Fmaj7 | IV7 | major seventh |
| **G7** | **V7** | **dominant seventh** (major triad + minor 7th) |
| Am7 | vi7 | minor seventh |
| Bø7 (Bm7♭5) | viiø7 | half-diminished |

- In minor, V7 (with the raised leading tone) is also a dominant seventh, and vii°7 is **fully diminished** [omt2-1-19].
- Seventh chords have four notes, so in four-voice writing nothing is doubled [omt2-1-19].
- The chordal 7th is a "tendency tone" and is never doubled [omt2-1-19].

### Inversions

- A chord is in **root position** when the root is the lowest note [omt2-1-16].
- If another chord tone is in the bass, the chord is **inverted**. Chord symbols show this with a slash: Cmi/E♭ (third in the bass), Cmi/G (fifth in the bass) [omt2-1-16]. In Roman numerals, figured-bass numbers follow the numeral: a superscript 6 means first inversion [omt2-1-19].
- A cadence example uses V4/2 (third-inversion dominant seventh) going to I6 (first-inversion tonic) [wiki-cadence].
- **[general knowledge]** (OMT 1.18 not saved) Full set:
  - Triads: root position (no figure), first inversion ⁶ (third in bass, e.g. C/E = I6), second inversion ⁶₄ (fifth in bass, C/G = I6/4).
  - Seventh chords: ⁷, ⁶₅, ⁴₃, ⁴₂ for root, third, fifth, seventh in the bass.
- Inversion keeps the chord's identity and function but changes how stable it sounds. Root position is the most stable. A second inversion is "unusual" for vii° [wiki-leading-tone, as a side note].

### Four-voice (SATB) basics that carry over to songs

Typical vocal ranges [omt2-1-19]:

| voice | range |
|---|---|
| Soprano | C4–G5 |
| Alto | G3–D5 |
| Tenor | C3–G4 |
| Bass | F2–D4 |

Other rules [omt2-1-19]:
- The leading tone is never doubled; it is a tendency tone that wants to go to the tonic.
- Adjacent upper voices are kept within an octave of each other.

## Where sources disagree or simplify

1. **What the top number of a time signature means.**
   - OMT says "number of beats" but scopes this explicitly to *simple* meters [omt2-1-09].
   - Wikipedia's notation article calls 6/8 "six beats per bar, each beat an eighth note" [wiki-musical-notation].
   - The metre article says 6/8 is compound duple, two beats each divided in three, and that compound signatures count *divisions*, not beats; conductors beat 6/8 in two [wiki-metre-music].
   - The metre article is the more careful one. The notation article simplifies.
2. **Root = lowest note?**
   - Wikipedia's key article defines the root as "the lowest pitch" of a chord [wiki-key-music].
   - OMT says the root is the bottom note only in root position, and chords are identified by root, quality *and* inversion [omt2-1-16].
   - Trust OMT.
3. **What "the minor scale" is.**
   - Wikipedia's key article gives one minor pattern, the natural minor [wiki-key-music].
   - OMT and the minor-scale article give three forms and stress that a key is simply "minor" [omt2-1-13, wiki-minor-scale].
   - "Natural minor" as a term was not common before the 20th century [wiki-minor-scale].
   - Which scales count as "minor" at all (Dorian, Phrygian, Locrian, pentatonic) "is not universally agreed upon" [wiki-minor-scale].
4. **What "diatonic" covers.**
   - Wikipedia's diatonic-scale article excludes harmonic and melodic minor because their half steps aren't maximally separated [wiki-diatonic-scale].
   - The scale article calls "major and natural minor" *the* diatonic scales [wiki-scale-music].
   - All seven modes are diatonic by the first definition [wiki-diatonic-scale].
   - The major-scale article loosely glosses "diatonic" as "each note name used once and in order" [wiki-major-scale].
5. **Counting semitones vs spelling.**
   - OMT advises *against* identifying intervals by counting half steps ("time consuming and often inaccurate"). It prefers the major-scale method, because spelling (A4 vs d5) carries meaning [omt2-1-15].
   - Integer pitch-class notation counts semitones and discards spelling by design [wiki-pitch-class].
   - **[inference]** For software, semitone arithmetic is fine for sound but loses the information about which way a note "wants" to move.
6. **Chord-symbol conventions differ.**
   - OMT writes minor as "Cmi" and the tonic seventh as "I7" [omt2-1-16, omt2-1-19].
   - Wikipedia writes "Cm/Dm", "IM7", "Cmaj7/CM7" [wiki-major-scale].
   - Some theorists use only upper-case numerals and leave quality implied [omt2-1-19].
7. **Consonance is historical, not fixed.**
   - The P4 was a consonance in some periods and a dissonance in others; minor 7ths became acceptable later [wiki-interval-music].
   - OMT says the categories "have varied with milieu" [omt2-1-15].
8. **Strong beats vs accents.**
   - Metrical strength puts 1 and 3 strong, 2 and 4 weak [wiki-beat-music].
   - Pop backbeat *accents* 2 and 4 on the snare. Crowds clap on 1 and 3 or on 2 and 4 [wiki-beat-music, wiki-syncopation].
   - So "strong" (metrical position) and "accented" (loudness/emphasis) are different things.
9. **Triad "emotions"** (happy, sad, scary) are a teaching aid in OMT, not a claim about perception [omt2-1-16].
10. **Minor details.** Wikipedia's key article says a staff has "five or more" lines; the notation article and OMT assume five [wiki-key-music, wiki-musical-notation]. The scale article has a 2026 "may need to be rewritten" banner, and the major/diatonic/pitch-class articles carry "needs more citations" banners [wiki-scale-music, wiki-major-scale, wiki-diatonic-scale, wiki-pitch-class]. OMT is the better-reviewed source where they overlap.

## Relevance to writing a sung melody over piano chords

Each point is a source fact plus an **[inference]** about melody writing. These are fundamentals only; cadence and phrase-level guidance belong to the companion notes on tonic and motion.

- **Put stressed syllables on strong beats.**
  - Beat 1 (then beat 3) in 4/4 is where the ear expects weight and where chords usually change [wiki-beat-music, omt2-1-09].
  - Meter came into music from poetic stress patterns [wiki-metre-music].
  - **[inference]** Put each line's important stressed syllables on beats 1/3, and unstressed syllables on weak beats or the "and"s. If a line starts on an unstressed syllable, start it as a **pickup** (anacrusis) before the bar line instead of forcing it onto beat 1 [omt2-1-09, wiki-beat-music].
  - Deliberately shifting a stress off the beat is **syncopation**, a stylistic choice, not an error [wiki-syncopation].
- **Melody notes on strong beats should usually belong to the current chord.**
  - A strong harmony on a weak beat is itself a kind of syncopation [wiki-syncopation].
  - Consonant intervals sound at rest, dissonant ones want to resolve [omt2-1-15].
  - **[inference]** On beats 1/3, sing a chord tone (root, 3rd or 5th of the piano chord). Put passing non-chord notes on weak beats and move them by step into a chord tone.
- **Note length is written, not implied.**
  - Long notes come from larger values, **dots** and **ties** across bar lines; silence is a written **rest** [omt2-1-08].
  - **[inference]** "Notes that end abruptly" is a duration problem. Phrase-final syllables generally want a long value (half, dotted half, tied whole), and the gap before the next phrase should be an explicit rest, not a truncation.
- **Phrases come in bar-groups.**
  - Hypermeter: bars group in 2s and 4s, with four-bar spans the prototype in country/pop forms [wiki-metre-music].
  - **[inference]** Lyric lines that fill a 2- or 4-bar unit and land on a strong bar sound "finished"; lines that stop mid-group sound unfinished.
- **Know where home is.**
  - The tonic is the note a piece is "oriented around and almost always conclude[s] with"; pieces often start and end on it [wiki-key-music, omt2-1-13].
  - The **leading tone** (7̂, a half step below) pulls toward it, and that pull is what makes major sound closed [omt2-1-12, omt2-1-13].
  - **[inference]** End the song, and usually the last phrase of each section, on 1̂ over the I chord. Approach it from 7̂ or 2̂ by step, with the piano on V → I.
- **In minor keys, raise the 7th near cadences.** The dominant chord in minor is normally major V (raised leading tone, e.g. E major in A minor) [omt2-1-19]. Avoid the harmonic-minor augmented-2nd leap 6̂→♯7̂ in a vocal line; melodic minor exists for exactly this [wiki-minor-scale].
- **Range.**
  - Typical comfortable ranges: soprano C4–G5, alto G3–D5, tenor C3–G4, bass F2–D4, each about an octave and a half [omt2-1-19].
  - **[inference]** Keep a pop vocal line within roughly an octave to a tenth in the singer's range, with the highest note saved for the climax of a phrase or chorus. In software, MIDI 60 = C4 = middle C [wiki-octave].
- **Mostly steps, occasional leaps.**
  - Stepwise (conjunct) motion means seconds; skips are a 3rd or more [wiki-interval-music].
  - **[inference]** Singable melodies are mostly stepwise. Use leaps for emphasis, typically followed by a step back in the opposite direction (common pedagogy, not stated in these sources).
- **Mood levers.**
  - Major vs minor, and the mode-brightness ladder (Lydian brightest → Locrian darkest), are the basic "bright vs somber" controls [omt2-1-14].
  - **[inference]** A melody that sounds "a bit somber" can be brightened by moving to major or a bright mode (Mixolydian, Lydian) rather than only changing tempo.
- **Pick the chord palette from the key.**
  - In a major key the available plain triads are I, ii, iii, IV, V, vi, vii°: three major, three minor, one diminished. In C: C Dm Em F G Am B° [omt2-1-19, wiki-major-scale].
  - Moves along the circle of fifths (ii → V → I) lead home most strongly [wiki-circle-of-fifths].
  - **[inference]** A lead-sheet-style spec (melody + chord symbols per bar + lyrics under notes) [wiki-musical-notation] gives a generator, or a checker, everything above in one place.
