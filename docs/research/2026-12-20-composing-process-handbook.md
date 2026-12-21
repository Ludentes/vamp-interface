---
status: live
topic: music-generation
---

# Composing a song melody, stage by stage: the handbook behind staged drafting

The composer's order of work, with the theory each stage rests on and the checks that enforce it. It gathers
in one place what we read about how music is written, how chords are built and resolve, and how sounds "go
somewhere", so it is not lost between research notes. It is the source of the stage briefs and validators
in `scripts/music_spec/staged.py`.

Sources (all saved): our notes `sources/2026-12-20-music-theory-basics/notes-fundamentals.md`,
`notes-tonic.md`, `notes-motion.md` (with their OMT, Wikipedia and paper citations), five pages added today
(`wiki-resolution-music`, `wiki-seventh-chord`, `wiki-secondary-chord`, `wiki-voice-leading`,
`wiki-chord-progression` in the same archive), and the prior-art reports
`sources/2026-12-20-lyric-melody-prior-art/report.md` (ReLyMe, TeleMelody, ROC, Pattison, Nichols 2009,
Dai 2020/2022) and `sources/2026-12-20-melody-eval-prior-art/report.md`. Synthesis and plan:
`2026-12-20-melody-grading-prior-art.md`.

## Why stages

Our first drafts were written in one pass, note by note, against a scorer; Kirill heard "a collection of
words". YuE2, which learned melody from real songs, beat them in both blind packs. A composer works top-down:
form, the harmonic route planned back from its cadences, a skeleton of structural notes, the rhythm of the
words, then the surface. TeleMelody's template (key, chords, beat positions, cadences, then melody) and
MusicFrameworks' plan (sections and phrases, then contour and rhythm) are machine versions of the same order.
The theory notes say it directly: analysis "works backwards from the goal: find the cadence, then the strong
predominant before it", and that is a habit for writing too (notes-motion, *The phrase model*).

## How chords are built

- **Triads** stack two thirds on a root: major (major third + minor third), minor (minor + major),
  diminished (minor + minor). Each scale degree carries one; in major: I ii iii IV V vi vii°; in minor:
  i ii° III iv **V** VI vii°, where V and vii° take the raised 7th (the leading tone), which is why the
  dominant in minor is normally a major chord (notes-fundamentals, *Triads in a key*).
- **Seventh chords** add a third above the triad. The one that matters most is the **dominant seventh**
  (V7: major triad + minor seventh, G–B–D–F in C) (notes-fundamentals, *Seventh chords*; wiki-seventh-chord).
- **Why major and minor triads**: of all three-note chords, only they contain a fifth (a clear root) and
  avoid seconds and sevenths, the roughest intervals (Parncutt; notes-tonic).
- **Inversions** put the third or fifth in the bass; they smooth the bass line but weaken a cadence: a full
  stop wants root-position V and I.

## How chords resolve

- **Dissonance resolves to consonance**: an unstable sound moves to a stable one, usually by step; delaying
  or redirecting it (a deceptive cadence) creates suspense (wiki-resolution-music).
- **V7 to I is the strongest resolution**: its tritone B–F (in C) closes inwards to C–E: the leading tone B
  rises a half step to C, the seventh F falls a step to E (notes-tonic, *The dominant and the leading tone*;
  wiki-resolution-music). Listeners expect it to land on I, or, in a deceptive cadence, on vi.
- **Tendency tones**: the leading tone (7) rises to 1; the chordal seventh (4 over V7) falls to 3; scale
  degree 6 tends to fall to 5, 4 to 3; 2 goes to 1 or 3 (notes-motion, *Tendency tones and voice leading*;
  wiki-voice-leading).
- **Secondary dominants** borrow the pull of V7–I for another chord: V/V (D or D7 in C) leads to V, V/vi
  (E in C) to Am. Normally followed by the chord they point at (wiki-secondary-chord). In pop and jazz they
  are a cornerstone; a phrase that tonicizes V before a half cadence sounds intentional.
- **Voice leading, "the law of the shortest way"**: keep common tones, move other voices to the nearest note
  of the next chord, prefer steps, follow a leap with a step back in the other direction (Rameau, Dürrnberger,
  Schenker's "melodic fluency"; wiki-voice-leading). In a sung melody this means mostly steps, leaps filled
  in by contrary steps, and tendency tones handled.
- **Common progressions** set and confirm the key: I–IV–V–I, I–vi–IV–V (the "50s progression"),
  ii–V–I. "An opening phrase I–IV–V–V, which ends on an unresolved dominant, may be answered by a similar
  phrase that resolves back onto the tonic": the period, in chords (wiki-chord-progression).

## Theory as algebra

Every device the validators name is a formula on the **line of fifths** (C = 0, G = +1, F = −1, F# = +6, Bb = −2;
a note's place is its letter's place plus 7 per sharp) or on the bar's tree of beat groups. Semitones are the
fifths mod 12 (×7), so two spellings 12 fifths apart (B and Cb) sound the same and read differently. The code calls
music21 and `scripts/music_spec/harmony.py`; the formulas say what they compute, and each row names the property
test that holds the code to it (`tests/music_spec/test_theory_properties.py`, run over all 15 spelled major keys and their 15 relative minors, and over every meter `Metre` accepts; source: the
*Glossary: device names as algebra* in `2026-12-21-music-frameworks-comparison.md`). The formulas are for Kirill's
review.

| Name | Algebra | Property test |
|---|---|---|
| Key, mode (Dorian, Mixolydian, …) | seven adjacent fifths around the tonic t: Ionian [t−1, t+5]; each mode translates the window: Lydian [t, t+6], Mixolydian [t−2, t+4], Dorian [t−3, t+3], Aeolian [t−4, t+2], Phrygian [t−5, t+1], Locrian [t−6, t] | `test_modes_are_windows_on_the_line_of_fifths` |
| Secondary (applied) dominant V/x | dominant-quality chord whose root = root(x) + 1 fifth; reads V in x's key; confirmed when x comes next | `test_applied_dominant_is_a_fifth_above_its_target` |
| Borrowed chord (modal mixture) | a root or chord tone inside the parallel minor's window [t−4, t+2] but outside the key's own | (rule tests in `test_harmony.py`; corpus agreement in `test_harmony_corpus.py`) |
| Picardy third | the song's last tonic with the major third (t+4) where the minor window holds the minor third (t−3) | `test_picardy_third_is_four_fifths_up_where_the_minor_window_holds_minus_three` |
| Neapolitan (bII6) | major triad on t−5, its third (t−1) in the bass; subdominant | `test_neapolitan_root_five_fifths_below_the_tonic_third_in_the_bass` |
| Augmented sixth (It/Fr/Ger) | chord on b6 (t−4) holding the A6 (+10 fifths above the bass); equal to the dominant seventh on b6 (m7 = −2) mod 12 because 10 ≡ −2 (mod 12), distinct on the line; read when T or S comes before and V after | `test_augmented_sixth_is_a_dominant_seventh_mod_12_spelled_apart` |
| Tritone substitution (subV7) | dominant seventh on root(V) − 6 fifths; its third and seventh are V7's seventh and third mod 12 | `test_tritone_sub_swaps_third_and_seventh` |
| Chromatic mediant | root ± 4 fifths (major third) or ∓ 3 (minor third) with a quality change, outside the window | (rule test in `test_harmony.py`) |
| Pentatonic, blues scale | minor pentatonic the 5-fifth window [t−3, t+1]; the blues scale adds t−6 (the blue fifth) | (blue-note role tests in `test_harmony_melody.py`) |
| Transposition, respelling | moving every root, bass and the key by the same number of fifths leaves every figure, kind and target unchanged, also across enharmonic keys (Gb and F#) | `test_analyse_is_invariant_under_transposition_and_respelling` |
| Declared key, local key | the key the plan, lead sheet or sidecar states (tonic + mode); the local key is the declared key in force at a time, changing only at a declared change. Never estimated | (`test_keys.py`) |
| Chord reading | (degree, alteration, quality, inversion, kind, function, target, confirmed) of a symbol in its local key and context | (`test_harmony.py`) |
| Metre | a bar's time signature as an ordered partition into beat groups (5/4 = 3+2, 7/8 = 2+2+3), `scripts/music_spec/meter.py`; position weights by depth: downbeat 1, group start 0.75, beat 0.5, division 0.25, subdivision 0.125. The groups partition the bar; the weights never invert music21's `beatStrength` (sixteenth and triplet-eighth grids) and rank exactly as it does for 2/4, 3/4, 4/4, 6/8, 12/8 and 5/4 as 3+2 or 2+3. ACE's time-signature field takes 2, 3, 4 or 6; the caption names the real meter ("in 5/4") | `test_group_starts_partition_the_bar`, `test_weight_never_inverts_music21`, `test_weight_rank_equivalent_to_music21_on_sixteenths` |
| Hemiola | a regrouping of the same span (3×2 against 2×3): 6/8 and 3/4 fill three quarters, 6/8 in two dotted-quarter groups, 3/4 in three quarter beats | `test_hemiola_is_a_regrouping_of_the_same_span` |
| Syncopation, push | a note at a weaker position held across a stronger one (Longuet-Higgins and Lee); its size is weight(strongest position crossed) − weight(onset), > 0 exactly when it is held across one; notes inside a style's named pattern are not charged. The score still counts today's rule: an onset of weight ≤ 0.25 held past the next beat. A push is a stressed syllable felt on the beat up to the style's push offsets later (electro swing: an eighth or a sixteenth) | `test_syncopation_size_is_the_weight_gain_exactly_when_held_across` (and `test_syncopation.py`, `test_push_rule.py`) |
| Feel (swing, laid-back) | the timing map applied at render time: a beat-local map (swing ratio, shuffle) plus a constant shift | performance slice (Task 35) |
| Motif transposition, inversion, retrograde | translation, negation and time reversal on the pitch line | (not yet tested) |

## Styles

The stage order is the same in every tonal style; the rules inside a stage are not. Everything stylistic the
checks use lives in one `Style` profile in `staged.py`: the chord roles (tonic, dominant, predominant, tonic
substitute), the cadence types with the chords they need and the scale degree the skeleton ends on, which
cadence ends a song and which leave a question, which notes count as chord tones (`stable_extensions`: a jazz
profile would add the 9th and 13th), whether the leading tone must rise and the seventh of V7 must fall, and the
numeric limits (step share, leap sizes, range, stress on beats, share of short notes). A run names its profile
(`staged_run.py --style`), the brief for each stage takes the profile's cadence list and handbook sections, and
the checks read the same profile.

Two profiles exist (`scripts/music_spec/styles.py`, which the checks and the scorers share): `common_practice`
(classical and pop harmony, the theory in this handbook) and `electro_swing` (*Electro-swing*, below). A new
style is a new profile plus its own handbook sections (how its chords are built and resolve), added when a song
needs it; a style's own section goes into every stage's brief.
Microtonal styles (quarter-tones, maqam) are out of scope for now: pitch is 12-tone MIDI in the spec, the
scorer, the phrase checker and its corpora and the preview, and ACE-Step and YuE2 were trained on 12-tone
music. The symbolic route could carry them: DiffSinger reads fractional MIDI pitch and OpenUtau carries it via
`PITD` (`sources/2026-12-20-symbolic-music/report.md`), so a microtonal song would go spec (cents) → OpenUtau.

## Stage 1: plan (form, line groups, climax)

- Decide sections and their length; a song phrase is usually 2 or 4 bars per lyric line.
- **Lines with matching syllable and stress patterns share a melody** (ROC's structure rule, ReLyMe's
  structure reward, Pattison's parallel lines; Dai 2022: real phrases repeat their rhythms). Mark them with the
  same letter (A, A); a primed letter (A') keeps the start and changes the end: the antecedent ends open,
  the consequent home (the period; notes-motion, *Phrase structure*).
- Plan the climax: one line, usually in the chorus, carries the highest note.
- *Checks*: a melody letter per line; lines the lyrics pair up share a letter; at least one repeat; equal bar
  counts within a group; a climax line.

## Stage 2: harmony and cadences, planned from the end

- Every line ends with a cadence, the punctuation of music (notes-motion, *Cadences*):
  PAC (V–I, melody on 1) is a full stop; IAC (V–I, melody on 3 or 5) a weaker stop; HC (ends on V) a comma
  or question; DC (V–vi) a surprise that promises a real ending later; PC (IV–I) an "amen".
- Match punctuation and position: a comma or a line in the middle of a period wants HC or IAC; the end of a
  section or song wants PAC; at least one line must end open, or every line sounds final.
- Inside the line, the phrase model T → PD → D → T: start on the home chord, move away through a
  predominant (IV, ii), reach the dominant, resolve (notes-motion, *The phrase model*).
- *Checks*: bars match the plan; the cadence named is the cadence written (V–I, ends on V, V–vi, IV–I); the
  song ends PAC; at least one HC or DC; line 1 starts on I; a comma does not get a PAC mid-section; lines of
  one melody share chords (a primed variant may change only its last bar).

## Stage 3: skeleton (structural notes, gravity)

- One structural note per chord, a chord tone, moving mostly by step or third: the melody's backbone
  (Schenkerian "fundamental line"; the theory notes' *Diagnosis rules*).
- **Gravity**: the skeleton falls towards a stable note at each cadence: PAC ends on 1 reached by step
  (from 2 or 7), IAC on 3 or 5, HC on 2, 5 or 7, DC on 1, 3 or 6 (Larson's gravity and magnetism, via
  Hatten; notes-motion).
- The climax line holds the highest skeleton note.
- *Checks*: chord tones; ≥ 75 % steps or thirds, nothing over a sixth; the cadence degree; PAC reached by step;
  climax placement; lines of one melody share the skeleton.

## Stage 4: rhythm of the words (prosody)

- **Stressed syllables on beats, longer notes on stresses** (Nichols 2009: 679 lead sheets; Pattison);
  **function words and unstressed syllables off the downbeat** (ReLyMe's auxiliary-word rule).
- **No rest or held note inside a word** ("broken phrase", ReLyMe); a rest belongs between words, best at
  punctuation.
- **A line ends on a held note or a breath** (the phrase-final lengthening of cadences; Dai 2020: longer notes
  at phrase ends); few notes shorter than an eighth (our drafts had far more than real songs).
- Lines of one melody with the same stress pattern share the rhythm.
- **Vary the note lengths.** Speech has long and short syllables, and so does a sung line: lengthen the stressed
  syllable and shorten the one before it (a dotted figure), and let a stressed syllable arrive just before the
  beat now and then (an anticipation, the pop syncopation). A run of equal eighths reads as recitation: the
  first staged draft (ru_S1) sang 7 to 11 in a row and scored 0.48 on rhythm, while the rated drafts rarely
  exceed 4 (measured over the Claude, Kimi and YuE2 drafts, 2026-12-20).
- **Leave room for the skeleton.** Each chord needs a note at its onset or within a beat of it to carry the
  skeleton note (a quarter of them may be missed, never the last chord's), and the line's last note carries the
  last skeleton note; a rest over the last chord makes the line unsingable (en_S1 stalled at the surface on
  exactly that). The plan stage already sends back a line whose bars leave no possible varied rhythm.
- *Checks*: syllable count; bar length; stresses on beats (≥ 80 %); nothing unstressed on a downbeat; no rest
  inside a word; the last syllable held (≥ a dotted quarter with its breath); ≤ 20 % notes under an eighth; at
  most 4 equal lengths in a row (a rest ends a run); the skeleton singable (a search over note-to-chord
  assignments, checked against the surface rules on 3,000 random lines with no disagreement).

## Stage 5: surface (melody between the skeleton notes)

- Sing the skeleton note at or within a beat of its chord; fill between with chord tones and **non-chord tones
  that move by step**: passing and neighbour tones, suspensions and appoggiaturas that resolve down by step
  (notes-motion, *Non-chord tones*).
- **Gap fill**: a leap of a fifth or more is followed by a step back the other way (Meyer, Narmour; voice
  leading's melodic fluency).
- **Tendency tones resolve**: a sung leading tone goes to the tonic (or steps down in a falling line); the
  seventh of V7 in the melody falls by step.
- Range about an octave and a third; the highest note in the climax line.
- *Checks*: skeleton notes present; the line ends on its skeleton's last note; non-chord tones approached or
  left by step; long downbeat dissonances resolve by step; gap fill; no leap over an octave; tendency tones;
  range; climax; lines of one melody share pitches.

## Stage 6: check the whole and listen

- The existing gates and scores (`score_spec.py`), the phrase checker as a floor, the LBDM boundary test
  (do the melody's strongest breaks fall at line ends?), then a blind pack with pairs.
- What no rule captures: a motif worth repeating, a hook, character. That is the drafter's job and the
  listener's verdict; the stages only make sure it is not lost under broken grammar.
- [ ] Theory code: run the review brief in *Reference models and review*.

## Reference models and review

Before writing a theory rule, name the library that models the concept (music21 for harmony and meter) and test
the rule against it and, for harmony, against the annotated corpus (the When in Rome subset under
`tests/fixtures/when_in_rome/`). Never hand-roll what the design's "use X" line names: a hand-rolled table or
parser looks finished and passes its own tests, while it quietly disagrees with the model everyone else uses
(the composer-fundamentals audit found function read from the root only, a hand-rolled key parser and degree
tables, each a "use music21" concept).

The review brief for theory code (every reviewer brief quotes it):

> List every 'use X' line in the design. For each, find the code that implements that concept and say whether it calls X. A hand-rolled table, parser or weight function for a concept the design assigns to a library is a High finding.

## Known gaps in the checks

From the code review of the stage checks (`exp_output/song_spec/review/subagent-review-staged.md`; the fixed
findings have regression tests in `tests/music_spec/test_scorer.py`). Still open:

- **The rhythm check covers the skeleton rules only.** A rhythm can leave each chord a note and still admit no
  surface melody, when other surface rules (tendency tones, gap fill) bite on a line with one note per chord
  (rhythm review L1: `C | G | C` with skeleton `C5 | B4 | G4` in 2/4, quarter notes). A full surface search at
  the rhythm stage would close it.
- **A primed variant (A') shares only chords and skeleton.** Its rhythm and pitches may differ from the first
  note, so the period's "same start" is not checked where it is heard (M10).
- **Chord roles ignore quality and inversion**: `Gm C` or `G/D C/G` count as V–I, and `Cm` counts as I in
  C major (L1).
- **Tendency tones on a line's last note are not checked**; the seventh rule covers only plain dominant
  sevenths, not 7sus4, 9 or 13 chords (L6).
- **Two chords per bar in 3/4** change in the middle of beat 2 (L7).
- **The English lyric file has no end punctuation**, so the comma rule and the open/closed line endings rely
  on section ends only for English (L8).
- **Extended chords are read since 2026-12-20**: 9, 11 and 13 chords, add9, 6/9, sus forms, altered dominants
  (7b9, 7#9, 7#11, 7b13, 7alt, combined like 7(b9,#11) or 13b9), and common spellings (M7, Δ, ø, °, -7).
  Their extensions count as chord tones. The ABC file keeps the nearest chord the YuE2 dialect accepts
  (G13sus4 → G7sus4, C6/9 → C6), because that vendored format allows only 15 qualities; the full symbols
  travel in the sidecar's `chords` list and every tool of ours reads them from there; a sidecar that disagrees
  with the ABC fails the gate. MusicXML gets the full symbol as written, with the closest MusicXML chord kind
  (no `<degree>` elements yet). A b9 on a plain triad is written `C(b9)`: `Cb9` reads as C-flat 9. Spaced
  chords in a lead sheet (`G7(b9, #11)`) split into two tokens; write them without spaces.
- **A jazz profile is still more than a profile** (M8): several rules are still constants in the code: step sizes, gap-fill return, the held line end, the
  beat window, the share of skeleton notes that may be missed, the bpm and bar limits, "start on I", the
  major/minor degree tables, and the `similar_lines` thresholds. The brief states the profile's numbers in a
  *Limits of this style* block that overrides the handbook's common-practice numbers.

## Electro-swing

The `electro_swing` profile (`scripts/music_spec/styles.py`; design
`docs/superpowers/specs/2026-12-21-electro-swing-profile-design.md`; research
`sources/2026-12-21-jazz-style/report.md`, *Rules for our jazz profile*). Swing-era melody and harmony over a
house beat: four on the floor at 115–130 bpm (122 is a good default), clap on 2 and 4, horn and piano stabs. The
drums and the backbeat live in the accompaniment; the melody's beat weights stay as in every other style (beat 1
strongest, then 3, then 2 and 4).

**Form.** 4/4 only. Each lyric section's bars add up to a multiple of 8 (a 4-line verse of 2-bar lines is 8
bars). Hooks are short lines that repeat unchanged: let the chorus hook come back word for word and note for
note, and keep its range small; repetition is the genre's glue. Intros and breakdowns are instrumental and are
added by the guide builder, not planned here.

**Chords.** Minor keys suit the genre best, but major is allowed. The vocabulary: i, im6, im7, iv, ivm6, V7,
V7b9, bVI7, VI7, I6, I6/9, a dim7 as a passing chord, and V7/V. Loops of 2 to 4 chords over 2, 4 or 8 bars,
repeated. Rules the checks apply:
- a dominant is a seventh chord: write V7 (or V7b9, V9, V13), not V; bII7 (the tritone substitute) and bVII7
  (the backdoor dominant) also count as dominants;
- the ii is a predominant only as m7, ø7 or a minor triad (Dm7, Dm7b5, Dm in C);
- a closing cadence (PAC) is a dominant seventh then a stable tonic: in a minor key i, im6, im7 (not im(maj7))
  or a major tonic (I, I6, I6/9, Imaj7); in a major key only the major forms I, I6, I6/9 or Imaj7, never a minor
  tonic; a half cadence ends on V7; the first line starts on the tonic (a vamp starts on i);
- extensions are chord tones by quality: over major chords the 9th, 6th and #11; over dominant chords the 9th
  and 13th; over m7 the 9th and 11th; over m6 the 9th; over ø7 the 11th and b13; over dim7 none;
- the leading tone need not rise (it may stay, as the 7th of Imaj7); the seventh of a dominant still falls by
  step.

**Pushes.** A stressed syllable sung an eighth or a sixteenth before a beat, and held over it, is heard on that
beat: it counts as on the beat for the stress rule and for the downbeat rule. For a push:
- put it just before beat 1 or beat 3 (the strong beats; before 2 and 4 also counts, but sounds weaker);
- the next syllable must not start on that beat (hold the pushed syllable, or rest through the beat);
- sing a tone of the chord that arrives on the beat: a pushed note is judged against the next chord, not the one
  under its onset (only when the note itself, or a rest after it, reaches the beat; if a melisma note takes the
  beat, the first note is judged against the chord under it);
- keep pushes a minority: at most 30 % of the song's stressed syllables (lines are free; the cap counts the whole
  song).
In the rhythm notation a push over the barline of a 2-bar line looks like `~2 2 2 1 7 ~2`: the stressed fourth
syllable starts on eighth 7, the "and" of beat 4, and is held into bar 2, so it is heard on bar 2's downbeat.

**Blue notes.** Swing melody bends the 3rd, 5th and 7th of the key flat. In a major key b3, b5 and b7, in a
minor key b5, are colour: over a tonic or dominant chord they may sit on a beat and be held, like an extension;
over other chords they are passing notes and move by step. Use them on a few held notes, mostly the b3 over a
major tonic or the b5 as a passing note.

**Patter.** Swing lyrics move fast: a syllable may be as short as 0.11 s (a sixteenth at 130 bpm is 0.115 s),
so short runs of sixteenths are fine; the share of notes shorter than an eighth stays at most 20 %.
