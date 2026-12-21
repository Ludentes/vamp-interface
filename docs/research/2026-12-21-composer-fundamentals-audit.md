---
status: live
topic: music-generation
---

# Composer fundamentals audit (2026-12-21)

Kirill: "we need to have good fundamentals. That chromatic chords are supported. That weak beat based genres are
supported." Then: "We don't just test for this. We need to build for this as well. So when we want blues or jazz they
become the tools we use." Then the goal: build every fundamental, and redo the main song as modal soul-jazz in the
manner of a 1964 Blue Note modal tune ("Cantaloupe Island"), vocal throughout. Instrumental sections are out of scope;
mastery of theory basics across harmony, melody, rhythm, meter, form and text setting is the goal.

This doc audits what the composer (`scripts/music_spec/`: `staged.py`, `staged_run.py`, `styles.py`, `spec.py`,
`score_spec.py`, `compose.py`) and the renderer (`scripts/music_symbolic/`: `score.py`, `accomp.py`, `drums.py`,
`midi_io.py`, `guide.py`) can do today, proves each answer with a probe, defines what "supported" means from sources,
and proposes a design direction and capability slices. It is research, not the design.

Probes (all read-only against production code, CPU): `exp_output/composer_fundamentals/probes/`
`p1_harmony.py` (chromatic devices), `p2_rhythm_meter.py` (syncopation, meters), `p3_form_modal.py` (blues form,
modes, vamps). Each writes a `.json` with its results next to it. Sources:
`docs/research/sources/2026-12-21-composer-fundamentals/` (76 pages saved, 7 failed fetches logged in its `fetch-log.jsonl`), plus
the earlier `2026-12-20-music-theory-basics/` and `2026-12-21-jazz-style/` archives.

Column meanings in every table: **compose** = can the staged composer produce it (brief, handbook section, chord
vocabulary, a format to write it in); **validate** = do the stage validators accept it (and not flag it wrongly);
**score** = do the scorers treat it right; **render** = does the renderer play it; **test** = is there a test.
Marks: yes, part (works by accident or with a wrong side effect), no.

## Headline

- **The notation is ahead of the music theory.** Every chromatic chord except an Italian sixth without its fifth
  parses (`spec.quality_intervals`), and the renderer voices it with the right bass. But chord function is read from
  the root alone (`Style.roles`: root interval above the tonic), so V/V is a "predominant", V/vi and every chromatic
  mediant are "other", a German sixth is a "tonic substitute", and no rule knows an applied chord's target.
- **The checks punish chromatic and modal melodies.** Gate G3 wants 80 % of the sung duration in the major/minor
  scale: a melody that sings the leading tones of its secondary dominants scores 50 % and fails, modal mixture 40 %,
  a 12-bar blues 75 %, a Dorian vamp 75 % (p1, p3). The Picardy third scores cadence 0.0; a German sixth resolving
  correctly is flagged ("the seventh of Ab7 must fall"); a secondary leading tone may leap away unflagged.
- **Weak-beat rhythm exists only as one device in one style.** The push rule (a stressed syllable an eighth or a
  sixteenth before a beat, held over it) is in `electro_swing` only. Common practice rejects every anticipation,
  the tresillo shape and a 6/8 anticipation. Dense sixteenth flows (funk, rap) fail the 20 % short-note cap and the
  4-equal-lengths rule in every style; triplets cannot be written (grid of a 32nd); a pickup into the next line
  cannot be written.
- **Beat weights are hard-coded and meters stop at 4/4 in the renderer.** Two weight functions (`Spec.metric_weight`,
  `styles.weight`) disagree on 2/4 and know no grouping (5/4 as 3+2, 7/8 as 2+2+3). The plan allows 2/4, 3/4, 4/4,
  6/8, 12/8; `score.build_song` refuses anything but 4/4, MIDI is always written 4/4, ACE's time-signature field
  takes 2, 3, 4 or 6 only and our cover driver always sends 4.
- **Form and harmony rules assume a common-practice song.** A blues AAB stanza is blocked twice (lines of one melody
  must share chords except the last bar; at least one line must end open), a tonic held for a bar after V–I breaks
  the cadence check (it reads the last two symbols, `C C`), keys cannot be modal (`key: F dorian` is rejected),
  every song must end with a PAC, and key changes fail gate G0.
- **The renderer has two textures** (nocturne, electro-swing house) and no swing, shuffle, backbeat kit, walking bass,
  comping, riff bass, skank or clave. Swing exists only as an experiment script
  (`exp_output/electro_swing/acceptance/scripts/swing_tempo.py`).

## Master table of fundamentals, ranked by how many styles need them

Styles counted: blues, jazz_standard, electro_swing, pop, rock, folk, Latin (bossa/salsa), reggae, plus the
acceptance target modal soul-jazz (MSJ). "n/9" = how many of these need it. Ranked by that, ties broken by how much
of the theory basics it carries. Detail per row in the sections below.

| # | Fundamental | compose | validate | score | render | test | n/9 | gap in one line |
|---|---|---|---|---|---|---|---|---|
| 1 | Beat-weight map per style and meter (grouping, backbeat, secondary strong beat) | part | part | part | no | part | 9 | hard-coded in two functions; no groupings; renderer 4/4 only |
| 2 | Anticipations and pushes (8th, 16th, over the barline) as shared vocabulary | part | part | part | part | yes (ES) | 9 | electro_swing only; cap and offsets not per style; renderer keeps written chord times |
| 3 | Scales and modes as data (Dorian, Mixolydian, Phrygian, Lydian, harmonic/melodic minor, pentatonic, blues) | no | no | no | n/a | no | 9 | key is major or minor; degree tables fixed; G3 counts mode tones as out of key |
| 4 | Chord function by Roman numeral (applied chords, mixture, N6, aug6, ct°7, subs, mediants) | part | part | part | yes | part | 8 | roles by root only; no target of an applied chord |
| 5 | Cadences and phrase endings per style (held tonic, Picardy, plagal/modal/blues endings, open-line policy) | part | part | part | n/a | part | 8 | reads last two symbols; PAC-final and open-line rules fixed |
| 6 | Chromatic melody rules (applied leading tones, aug6 outward, b6 to 5, chromatic passing, blue notes) | part | part | no | n/a | part | 8 | G3 in-key share; no applied-leading-tone rule; aug6 flagged wrongly |
| 7 | Accompaniment patterns as data (backbeat kit, comping, walking/riff/tresillo bass, skank, arpeggio per grouping) | n/a | n/a | n/a | part | part | 9 | two hard-coded textures |
| 8 | Feel at render time (swing ratio, shuffle, straight, laid-back microtiming) | part | n/a | n/a | no | no | 6 | swing only in an experiment script |
| 9 | Form templates (AAB blues, 12/16/32-bar, AABA, verse-prechorus-chorus-bridge, repeated melody over new chords) | part | part | part | part | part | 9 | group rule, open-line rule; no section templates |
| 10 | Text setting under syncopation (density per style, stress on 2 and 4, RU/EN stress, melisma as style) | part | part | part | n/a | part | 9 | short-note cap, equal-run cap and stress rule are not style data beyond 3 fields |
| 11 | Non-functional harmony (vamp, ostinato/riff, pedal point, modal moves, harmonic rhythm per section) | part | no | part | part | no | 7 | every line needs a functional cadence; vamp scores 0.75 on harmonic rhythm |
| 12 | Rhythm values beyond the grid (triplets, tuplets, swung 8ths as written, fermata) | no | no | no | no | no | 6 | 0.25-eighth grid; triplets rejected |
| 13 | Pickups and phrase lengths (anacrusis across lines, 3- and 5-bar phrases, line > 4 bars) | no | no | part | part | no | 7 | lines start on barlines; bars 1-4 |
| 14 | Melody craft (motif, sequence, hook, call and response within the vocal) | part | part | part | n/a | part | 9 | groups give repetition; no motif/sequence rules |
| 15 | Compound and triple meters end to end (3/4, 6/8, 12/8) | yes | yes | part | no | part | 6 | renderer and MIDI refuse; ACE caption fixed at 4 |
| 16 | Modulation and tonicisation (pivot, direct, last-chorus lift) | no | no | no | part | no | 5 | one key per song; G0 fails a [K:] change |
| 17 | Extended and altered dominants as colour (b9, #9, #11, b13) | yes | yes | yes | part | yes | 5 | nocturne left-hand window drops the tension |
| 18 | Odd and additive meters (5/4, 7/8, 7/4, 9/8, mixed) | no | no | part | no | no | 2 | plan rejects; no groupings; ACE cannot be told |
| 19 | Dynamics and articulation (accents, staccato, crescendo) in the spec | no | n/a | n/a | part | no | 9 | none in the spec; render has fixed velocities |
| 20 | Voice types and duets (male ranges, second voice, harmonies) | no | part | part | part | no | 9 | one female range (A3-A5) |
| - | Non-12-TET (quarter tones, maqam) | no | no | no | no | no | 0 | out of scope (research only) |
| - | Instrumental sections (intros, breaks, solos) | - | - | - | part | - | - | out of scope by Kirill's ruling; intros/outros only as a song needs them |

Rows 19-20 are needed everywhere but change the theory least; they sit low on purpose (Kirill: theory mastery first).

## Chromatic harmony

### What sources say "supported" means

From Open Music Theory 2e (OMT2, CC BY-SA; chapters saved as `omt2-4-14-tonicization`, `omt2-4-15-modulation`,
`omt2-5-01-modal-mixture`, `-5-02-neapolitan`, `-5-03-augmented-sixths`, `-5-04-common-tone-chords`,
`-5-06-chromatic-modulation`, `-5-07-dim7-reinterpretation`, `-5-13-altered-extended`, `-5-15-mediants`) and the
Wikipedia pages saved next to them. The concrete rules a validator would check:

- **Applied (secondary) chords V/x, V7/x, vii°/x, vii°7/x, viiø7/x**: x is a major or minor diatonic triad (not
  vii°); the applied chord is followed by x (or by another applied chord in a chain, or deceptively); its third is
  the temporary leading tone and rises by step to x's root; its seventh falls by step. (OMT2 4.14.)
- **Modal mixture** in major: iv, iv7, ii°, iiø7, bVI, bVII, bIII, i (and the Picardy third in minor, the reverse).
  "Mixture changes the quality of a chord, but not its function"; b6 tends down to 5, b3 to 2 (OMT2 5.01).
- **Neapolitan bII6**: a predominant, major triad on b2, usually first inversion; b2 falls to the leading tone (a
  diminished third) through V or V7, often via the cadential 6/4 (OMT2 5.02).
- **Augmented sixths** It+6, Fr+6, Ger+6: predominants built on b6 in the bass with #4 above; "they have no root,
  and they resolve to a root-position dominant chord"; b6 falls and #4 rises to 5 (outward). Ger+6 often goes through
  the cadential 6/4 to avoid parallel fifths (OMT2 5.03).
- **Common-tone chords** ct°7 and ct+6: embellish a major triad or dominant seventh (usually I or V) and share its
  root; neighbour motion, no function (OMT2 5.04).
- **Diminished passing chords**: #i°7, #ii°7 between diatonic chords a step apart; reinterpretable enharmonically
  for modulation (OMT2 5.07).
- **Tritone substitution** bII7 for V7, resolving down by half step; **backdoor** bVII7 to I (`wiki-tritone-substitution`,
  jazz archive `omt-substitutions`, `wiki-backdoor`).
- **Chromatic mediants**: roots a third apart, same quality, one common tone (III, bIII, VI, bVI in major);
  doubly chromatic with no common tone (bvi); colour moves, often outside a phrase model (OMT2 5.15).
- **Extended and altered dominants**: 9, 11, 13 and b9, #9, #11, b13, alt; tensions resolve with the chord
  (b9 down, #9 to the next chord's third/ninth) (OMT2 5.13; jazz archive `omt-chord-symbols`).
- **Modulation**: pivot chord (diatonic in both keys), direct (phrase-to-phrase), chromatic pivot; tonicisation is
  local (an applied chord and its target), modulation is confirmed by a cadence in the new key (OMT2 4.15, 5.06).
- **Line clichés**: one voice moving chromatically over a held chord (i, i(maj7), i7, i6) (`wiki-line-cliche`).
- **Blue notes**: b3, b5, b7 over a major-key blues; sung over I7 and IV7 as colour, not resolved
  (OMT2 6.09 blues scale, `omt2-7-08-blues-schemas`).

### Per device (probe p1 unless stated)

| device | express | validate | score | render | test | build: compose / play | gap |
|---|---|---|---|---|---|---|---|
| V/V, V7/V (D7 in C) | yes | part: role PD (cp), other (ES) | part: G3 counts F# out of key | yes | no | brief mentions V/V; no menu; plays | applied-chord function and target; G3 |
| V/vi, V/ii, V/IV (E7, A7, C7) | yes | part: other, TS, T | part: 50 % in key, G3 fails | yes | no | no menu; plays | same |
| vii°7/x, viiø7/x (F#dim7) | yes | part: other | part | yes | no | no; plays | same |
| secondary leading tone resolution | n/a | no: F# over D7 may leap away | no | n/a | no | no rule in brief | add rule |
| borrowed iv, iv6, ii°, iiø7 | yes | yes (PD by root) | part: Ab counts out of key | yes | no | no menu; plays | mixture-aware in-key, b6 to 5 |
| borrowed bVI, bVII, bIII | yes | part: bVI = TS, bVII/bIII = other; bVI–bVII–I not a cadence | part: 40 % in key | yes | no | no menu; plays | modal cadences (bVII–I, iv–I) |
| Picardy third | yes | yes (cp cadence ignores quality) | no: cadence 0.0 | yes | no | no | scorer tonic test by quality |
| diminished passing #i°7 | yes | part: other | part | yes | no | no | function "passing" |
| common-tone °7 (Ebdim7 over C) | yes | part: other | part | yes | no | no | function "embellishing" |
| Neapolitan bII6 (Db/F) | yes | part: other; melody Db to B passes | part | yes | no | no | function PD |
| It+6 | no: `Ab7(no5)` unknown | - | - | - | no | no | a no-5 spelling, or a +6 symbol |
| Fr+6, Ger+6 (as Ab7b5, Ab7) | yes (as dominant spellings) | **wrong**: "the seventh of Ab7 must fall" when F# rises to G | part | yes | no | no | aug6 as its own chord kind; outward resolution |
| tritone sub bII7 | yes | part: ES only (cp: PAC fails) | part: cp cadence 0.7 | yes | yes (ES) | ES brief only | shared jazz rule, not ES-only |
| backdoor bVII7 | yes | part: ES only | part: cp 0.7 | yes | yes (ES) | ES brief only | same |
| chromatic mediants III, bIII, VI, bVI, bvi | yes | part: other/TS; passes inside a line | part | yes | no | no | function "colour"; no cadence role |
| altered dominants b9 #9 #11 b13 alt | yes (sidecar; ABC keeps nearest native) | yes (dominant) | yes | part: nocturne LH window (D3-A3) drops the tension (G7b9 voiced G-B-D-F without Ab; G7#11 two notes) | yes (parse) | brief lists them; plays without colour | voice tensions in the right hand or a wider window |
| modulation, pivot or direct | part: ABC carries `[K:G]`, lead sheet and plan one key | no: G0 fails a key change; PAC in new key fails | no: cadence 0.0, G3 67 % | part | no | no | key per section |
| tonicisation (V/x chain inside a key) | yes | part | part: key_drift drops (0.0 on an applied chain) | yes | no | no | in-key relative to the local key |
| line cliché i, i(maj7), i7, i6 | yes | yes (same root = T) | yes | yes | no | no | nothing structural; a brief example |
| blue notes | yes | ES only | ES only (G3 75 % in cp) | yes | yes (ES) | ES brief | blues and jazz profiles |

## Weak-beat genres and rhythm

### What sources say "supported" means

- **Straight syncopation** in pop/rock "can be understood as taking a square rhythm and shifting some of the notes
  early by half the duration"; nearly even divisions give the **tresillo 3+3+2** (OMT2 7.01, `wiki-tresillo`).
  Rule: a stressed syllable may sound an eighth or a sixteenth before a strong beat when held over it (it is heard
  on that beat); our push rule already is this rule. Tan, Lustig and Temperley's rock corpus (jazz archive
  `tan-lustig-temperley-2019-anticipatory-syncopation`) measured anticipatory syncopation of stressed syllables at
  about 23 %: the share is a style number, not zero.
- **Moderate syncopation is the groove optimum**: an inverted-U between syncopation, wanting to move and pleasure
  (Witek et al. 2014, PLOS ONE, `witek-2014-syncopation-groove`). Rule: a scorer band per style, not "more is better".
- **Backbeat**: snare on 2 and 4 in a 4/4 drum beat (OMT2 7.02, jazz archive `wiki-backbeat`). It belongs to the
  accompaniment; lyric stresses on 2 and 4 are already "on a beat" in our weights.
- **Reggae**: offbeat skank chords on the "and"s, one-drop drum with the kick and snare on beat 3, beat 1 empty
  (`wiki-skank`, `wiki-one-drop`, `wiki-reggae`).
- **Clave and tresillo**: 3-2 and 2-3 son/rumba clave, a two-bar rhythmic key that the melody and the
  accompaniment respect; tresillo in bass lines (`wiki-clave`, `wiki-tresillo`; Toussaint 2005 Euclidean rhythms,
  `toussaint-2005-euclidean-rhythms`). Bossa nova: anticipated bass and syncopated guitar (`wiki-bossa-nova`).
- **Funk**: sixteenth-note syncopation, ghost notes, "the one" (`wiki-funk`, `wiki-ghost-note`).
- **Rap flow**: rhythm and accent of syllables against the beat, rhyme placement, syncopated delivery over a
  backbeat (Adams 2009, MTO 15.5, `adams-2009-mto-flow-rap`; `wiki-flow-rap`). Rule: a much higher sixteenth
  density and stresses on e/a positions are allowed.
- **Afrobeats and dancehall/dembow**: 3+3+2 based patterns over four on the floor (`wiki-afrobeats`, `wiki-dembow`).
- **Metrical dissonance**: hemiola (3 groups of 2 against 2 groups of 3), grouping and displacement dissonance
  (OMT2 11.06, `wiki-hemiola`, `wiki-cross-beat`, `wiki-polymeter`).
- **Anacrusis**: the pickup before the first downbeat of a phrase (`wiki-anacrusis`); in songs most lines start
  with a pickup (OMT2 7.03).
- **Swing and shuffle**: long-short eighths (jazz archive report: swing ratio falls with tempo, about 2:1 slow,
  near 1:1 fast; Benadon, Friberg, Butterfield) and the 12/8 shuffle of blues (`wiki-shuffle`).

### Per capability (probes p2, p3)

| capability | exists | where | build: compose / play | gap | needed by |
|---|---|---|---|---|---|
| beat weights per meter | part | `spec.Spec.metric_weight` (quarters), `styles.weight` (eighths) | brief has no weight map; render n/a | two functions disagree (2/4 beat 2: 0.5 vs 0.75); a 16th and an 8th offbeat weigh the same in `styles.weight`; not style data | all |
| backbeat-placed stresses (on 2 and 4) | yes | weight >= 0.5 counts as a beat | composer may do it; ES drums clap 2 and 4 | no style can prefer 2 and 4 | rock, pop, reggae, MSJ |
| 8th/16th anticipation held over a beat | part | `styles.felt`, ES only; cp rejects (p2) | ES brief; renderer plays the written onset; texture does not anticipate the chord | per-style offsets and caps; a common-practice/pop cap of about 0.2 | all |
| anticipation over the barline | part | ES only | same | same | pop, Latin, MSJ |
| offbeat phrase start, delayed entry | yes | a leading rest `~n` (p2 passes) | yes | none | all |
| pickup into the next line (anacrusis) | no | rhythm counts syllables per line; lines start on barlines | no | a pickup slot that belongs to the next line | folk, pop, jazz, blues |
| tresillo / 3+3+2 placement | part | ES only, as pushes, counted against the push cap | no clave/tresillo texture | a named pattern not charged as pushes | Latin, Afrobeats, reggaeton, pop |
| funk 16th density, ghost notes | no | 20 % short-note cap, 4-equal-run cap in every style (p2: 73 % short fails) | no | per-style density and run caps; ghost notes in the drum texture | funk, MSJ, rap, Latin |
| rap flow (e/a stresses, dense 16ths) | no | stress-on-beat 0.8 and both caps fail (p2) | no | a flow profile; rhyme placement | hip-hop |
| hemiola / cross-rhythm | no | a 6/8 line stressed as 3/4 fails (p2) | no | grouping dissonance as an allowed device | Latin 6/8, folk, jazz waltz |
| triplets and tuplets | no | grid of 0.25 eighths; `0.6667` rejected (p2) | no | thirds in the rhythm format, ABC tuplets | blues, jazz, gospel, pop |
| swing / shuffle at render | no | experiment script only | no | a `feel` stage in the renderer (ratio by tempo) | blues, jazz, ES |
| offbeat skank, one drop | no | - | no | texture | reggae, ska |
| clave, anticipated bass | no | - | no | texture | Latin, bossa |
| comping, walking bass | no | - | no | textures | jazz, MSJ, blues |
| riff/ostinato bass | no | - | no | texture | MSJ, rock, funk |
| text stress under syncopation (RU/EN) | part | stress fit uses felt onsets (ES) | ES only | secondary stress, function words on beats, per-language tolerance | all |

## Meters

Kirill asked how 5/4 and others are supported. Probes p2 (`compose_build_meters`, `validate_plan_meters`,
`weight_grids`, `render_build_song`).

| meter | compose (plan) | lead sheet / ABC | validate (weights) | score (Spec weights) | render | ACE | test | gap |
|---|---|---|---|---|---|---|---|---|
| 4/4 | yes | yes | yes | yes | yes | "4" | yes | - |
| 2/4 | yes | yes | yes (beat 2 = 0.75) | part (beat 2 = 0.5) | no | "2" possible, not sent | no | weights disagree; renderer |
| 3/4 | yes | yes | yes | yes | no: "only 4/4 is supported" | "3" possible, not sent | part (rhythm_feasible) | renderer, MIDI, texture, caption |
| 6/8 | yes | yes | yes (beat = dotted quarter) | yes | no | "6" possible, not sent | part (push rule test) | same |
| 12/8 | yes | yes | yes | yes | no | not in ACE's list | no | same; blues shuffle as 12/8 |
| 5/4 (3+2 or 2+3) | no: rejected | yes | no: KeyError | part: five equal beats, no secondary strong beat | no | not in ACE's list | no | grouping data |
| 7/8 (2+2+3) | no | yes | no | wrong: every eighth weighs 0.5, no groups | no | no | no | grouping data |
| 7/4 | no | yes | no | part | no | no | no | grouping data |
| 9/8 (2+2+2+3, or 3+3+3) | no | yes | no | part (as 3x3 compound) | no | no | no | aksak grouping |
| mixed meters | no | no: one `meter:` header | no | part (Spec bars carry a meter each) | no | no | no | meter per bar or section |

What text setting and accompaniment need per grouping (sources: `wiki-additive-rhythm`, `wiki-quintuple-meter`,
`wiki-septuple-meter`, `wiki-aksak`, `wiki-time-signature`, OMT2 11.03): a meter is a list of beat groups
(5/4 = [3, 2] or [2, 3] quarters; 7/8 = [2, 2, 3] eighths; 9/8 aksak = [2, 2, 2, 3]); the first group's start is
the downbeat (1.0), each other group start is a secondary strong beat (0.75 for the first after the downbeat in long
bars, else 0.5), pulses inside a group 0.25. Stressed syllables go on group starts; a long group (3) may take a held
stressed syllable. Accompaniment patterns follow the groups (bass on each group start, arpeggio or comping inside a
group); a drum pattern per grouping. ACE: the time-signature field cannot say 5 or 7 (`acestep/constrained_logits_processor.py`,
valid 2/3/4/6), so for odd meters the guide's timing carries the meter and the caption names it in words.

## Other fundamentals (Kirill: "what other fundamentals are we forgetting")

| fundamental | compose | validate | score | render | test | gap (code checked) |
|---|---|---|---|---|---|---|
| scales and modes | no | no: `key: F dorian` rejected (p3) | no: Dorian 6th out of key, G3 75 % | n/a | no | key = tonic + mode; degree tables and blue notes per mode |
| non-functional harmony (vamp, pedal, riff, quartal, power chords) | part (chords parse; C5 is a power chord) | no: every line needs a functional cadence; held chord breaks cadence reading | part: vamp harmonic rhythm 0.75-0.875 | part: voicings by tertian priority, no quartal | no | modal and loop cadences; harmonic rhythm band per style/section |
| rhythm beyond the grid (tuplets, fermata, rit., tempo changes) | no | no | no | part: nocturne tempo shaping, line ritardando | no | tuplets; tempo per section |
| form (pre-chorus, bridge, AABA, 12/16/32-bar, endings) | part: sections from the lyric file; groups | part: blues AAB blocked; PAC-final fixed | part | part | part | section templates; group variants over new chords |
| melody craft (motif, sequence, hook, range per voice) | part: groups, climax line | part | part: development, literal repeat, chorus recall | n/a | part | motif and sequence as stage artifacts |
| text setting (melisma style, repeats, rhyme) | part | part | part (ReLyMe-style scores) | n/a | yes | melisma share per style; rhyme placement |
| texture and arrangement (bass types, second voice, countermelody, call and response) | no | n/a | n/a | part: two textures | part | texture library; vocal harmony later |
| dynamics and articulation | no | n/a | n/a | part: fixed velocities, one legato rule | no | accents/staccato fields in the spec |
| feel (microtiming, laid-back, ahead) | no | n/a | n/a | no | no | feel stage |
| voice types, duets | no | part: one range A3-A5 | part | part | no | range per voice |
| non-12-TET | no | no | no | no | no | out of scope |

Missed in the candidate list and treated as fundamental by the sources: **cadence reading by harmonic change, not
symbol** (OMT2 4.01: a cadence is a harmonic arrival; ours breaks on `G7 C | C`, p3), **harmonic rhythm placement**
(chords change on strong beats; we allow two per bar only, so `Dm7 G7 C` in one bar is refused and 3/4 splits in the
middle of beat 2, handbook Known gaps L7), **inversions and bass line as a voice** (we read slash chords but no rule
uses them, Known gaps L1), and **phrase rhythm / hypermeter** (OMT2 11.05: 2-, 4- and 8-bar groups; our
`section_bars_multiple` is a first step).

## The three acceptance consumers

### blues

Features from sources (`wiki-twelve-bar-blues`, OMT2 7.08 blues schemas and 6.09 blues scale, `wiki-shuffle`,
`wiki-call-response`): 12-bar form I7 | IV7 | I7 | I7 || IV7 | IV7 | I7 | I7 || V7 | IV7 | I7 | (V7); dominant-seventh
chords on I, IV and V are stable (the tonic is a dominant seventh); blue notes b3, b5, b7 against major-key chords;
AAB lyric stanza (line repeated, then answered); call and response (the vocal sings two bars, the answer fills
two); shuffle or swing feel, or 12/8.

Tools it needs from the master table: 1 (weights; 12/8), 2 (pushes), 3 (blues scale, mixolydian colour),
4 (I7 as tonic, IV7, V7, turnaround V7), 5 (blues endings: I7 as a final tonic, plagal IV7–I7, no open line
required), 6 (blue notes), 7 (shuffle comping, walking or boogie bass, backbeat kit), 8 (shuffle), 9 (12-bar, AAB:
same melody over I7 then IV7), 10, 12 (triplets), 13 (pickups), 15 (12/8 render).

### jazz_standard

Features (jazz archive `report.md`, OMT2 jazz chapters `omt-ii-v-i`, `omt-substitutions`, `omt-jazz-voicings`,
`wiki-walking-bass`, `wiki-comping`, `wiki-32-bar-form`): ii–V–I in major and minor, secondary dominants and
chains, tritone subs, backdoor, extended and altered chords, AABA 32 bars, swing eighths, anticipations of chord
changes, walking bass, rootless comping on Charleston-type rhythms, tonicisation of IV and ii, a bridge in another key.

Tools: 1, 2, 4 (all applied chords, subs, mediants), 5, 6, 7 (walking bass, comping), 8 (swing), 9 (AABA), 10, 12
(triplets), 13 (pickups), 14, 16 (bridge tonicisation, modulation), 17 (tensions voiced).

### modal soul-jazz (the main song, in the manner of "Cantaloupe Island")

Features from sources only (no quotation; we write our own melody, riff, chords and lyrics): a minor key at a
laid-back tempo with an **even-eighths** feel (Guitar World, `guitarworld-cantaloupe-changes`); **three chords, each
held for several bars**, over a **funky piano ostinato** (`schaefer-cantaloupe`, `wiki-cantaloupe-island`); the tune
itself sits on a **minor pentatonic** collection; form **A repeated, then B repeated** (`saxstation-cantaloupe-1`);
the chord moves are modal/colour moves (a minor-seventh tonic in a Dorian reading, a dominant seventh a major third
below as a mediant move, and a minor seventh a minor third below; the charted symbols come from a low-authority
lesson page and are not needed: we write our own); modal jazz "chose not to write their pieces using conventional
chord changes, but instead using modes" (`wiki-modal-jazz`); soul jazz draws on blues and gospel, groove first
(`wiki-soul-jazz`); 1964 quartet of piano, cornet, bass and drums (`wiki-empyrean-isles`). Vocal throughout (no
instrumental breaks).

Tools: 1 (straight-eighth weights with a backbeat), 2 (eighth and sixteenth anticipations, over the barline),
3 (Dorian, minor pentatonic), 4 and 11 (modal chord moves, mediant and half-step moves, non-functional loop),
5 (modal cadences: i held, IV7–i, bVI7–i; no PAC required), 6 (Dorian 6th and blue notes in key), 7 (piano ostinato,
riff bass, straight-eighth kit with ghost notes, horn-style backing figures under the voice), 9 (16-bar A A B B),
10 (16th density allowed), 13 (pickups), 17 (m7/m9/13 voicings).

Recommended order of the acceptance runs: **blues first** (smallest harmony, tests AAB form, the dominant-seventh
tonic, blue notes, shuffle), **jazz_standard second** (the full chromatic set, walking bass, comping, swing), **modal
soul-jazz Umka last** (the goal; it needs modes and non-functional harmony that blues and jazz do not). Modal
soul-jazz could replace jazz_standard as the first jazz target, since it needs fewer functional-chromatic tools; we do
not recommend it, because the goal is that all fundamentals are built and jazz_standard is the test that the
chromatic set works.

## Proposed design direction (not the design)

**Data in the Style profile** (styles.py; each default reproduces today's behaviour):

- `meter_groups`: meter -> beat groups and weights (5/4 = 3+2, 7/8 = 2+2+3 ...), the single source for
  `Spec.metric_weight`, `styles.weight`, `beat_eighths`, `rhythm_feasible` and the renderer's patterns;
  `allowed_meters` stays as the plan check.
- `syncopation`: push offsets, push cap per song, short-note cap, equal-run cap, sixteenth density band, a named
  pattern list (tresillo, clave) not charged as pushes, a syncopation score band (Witek's inverted U).
- `mode` vocabulary: allowed modes per style and per mode degree tables, chord-scale table, blue notes per mode.
- `chord_vocabulary`: allowed Roman-numeral kinds (applied, mixture, N6, aug6, ct°7, subs, mediants, modal moves,
  extensions by quality), each with its function class and its resolution rule id; the brief prints it as a menu.
- `cadences` and `phrase_policy`: which endings close and which leave a question per style (blues I7 close; modal
  i held, IV7–i; PAC-final optional), whether an open line is required.
- `voice_leading`: allowances (leading tone may stay; seventh falls; applied leading tones rise; aug6 outward; b6 to 5;
  blue notes free over T and D).
- `form`: section templates (12-bar AAB, 16-bar AABB, AABA 32), group-variant rule (same melody over new chords for
  blues), phrase lengths allowed (bars per line 1-8), pickups allowed.
- `texture`, `feel`: accompaniment pattern names per section (comping, walking, riff, skank, clave, backbeat kit,
  ostinato) and a feel (straight, swing ratio by tempo, shuffle, laid-back ms).

**Shared logic** (not per style): Roman-numeral analysis of each chord in its local key (`analyse(chord, key,
next_chord)` -> degree, quality, applied target, function class), cadence reading on harmonic change, the in-key
share made relative to the local key and mode plus chord tones, the push/anticipation rule on any grid, the
rhythm-format grammar (thirds for triplets, a pickup slot), the texture engine that renders patterns over chord spans
and meter groups, the feel stage, and the MIDI writer with real time signatures.

**Generative side**: each fundamental reaches the composer three ways: a handbook section (how the device is built and
resolves, with a short example), the style's menu in the stage brief (the chord kinds and rhythm devices it may
use), and validator messages that name the device ("D7 is V/V: it should go to G"). Deterministic generators stay in
the renderer (patterns, voicings, feel); the melody and harmony stay with the LLM stages plus checks.

## Capability slices (ordered; each ends usable)

A slice is done when the composer can write it (brief + handbook + menu), the validators and scorers accept it and
reject its misuse, the renderer plays it, and a test covers all three. Sizes are working days with tests.

1. **Meter and beat-weight foundation** (2.5 d). One weight function from `meter_groups`; fix the 2/4 disagreement;
   16th level; renderer and MIDI for 2/4, 3/4, 6/8, 12/8 (nocturne arpeggio per beat group); guide and cover driver
   send ACE time signature 2/3/4/6 from the spec. Tests: the weight grid table per meter; a 3/4 and a 6/8 staged draft
   build end to end; MIDI time signature round-trip.
2. **Roman-numeral analysis and cadence reading** (3 d). `analyse()` with applied chords, mixture, N6, aug6, ct°7,
   passing °7, subs, mediants; cadences read on harmonic change (held tonic passes), Picardy scored as a tonic,
   cadence policy per style. Tests: p1's tables as parametrised cases (each device's function and target), the held
   tonic and Picardy regressions.
3. **Chromatic melody rules and a fair in-key share** (2 d). Applied leading tones rise, aug6 outward (fixes the false
   "seventh of Ab7" flag), b6 to 5, chromatic passing tones; G3 counts chord tones and the local key's scale. Handbook
   chapter *Chromatic chords* and the chord menu in the harmony brief. Tests: p1 surface cases; a secondary-dominant
   melody and a mixture melody pass G3, a random chromatic melody still fails.
4. **Modes and scales** (2.5 d). Key = tonic + mode; degree tables, roles and blue notes per mode; Dorian, Mixolydian,
   Aeolian, Phrygian, Lydian, harmonic/melodic minor, pentatonic and blues collections; modal cadences (bVII–I,
   IV7–i, iv–I). Tests: `key: F dorian` plans; a Dorian vamp passes G3; mode-specific cadences accepted and a
   PAC-less modal song ends legally.
5. **Anticipations and syncopation as shared style data** (2 d). Push offsets, caps, density bands, named patterns
   (tresillo, clave) per style; common practice/pop gets a small push cap; the texture anticipates the chord change
   under a pushed note when the style says so. Tests: p2 rhythm cases flip from fail to pass per style; the push cap
   and density limits still reject excess.
6. **Rhythm grammar: triplets and pickups** (2 d). Thirds in the rhythm format and ABC tuplets; a pickup slot that
   belongs to the next line; lines of 1-8 bars. Tests: triplet line round-trips to ABC and MIDI; a pickup line passes
   the stress rule and renders on the right beat.
7. **Form templates and non-functional harmony** (2.5 d). Section templates (12-bar AAB, 16-bar AABB, AABA 32),
   group variants over new chords, open-line policy per style, vamp/ostinato/pedal lines, harmonic-rhythm band per
   style; three chords per bar where the meter allows, changes on beats. Tests: a blues AAB stanza and a 4-bar vamp
   pass; a random chord salad still fails.
8. **Texture library and feel** (4 d). Pattern engine over chord spans and meter groups: backbeat kit with ghost notes,
   shuffle, swing ratio by tempo (production version of `swing_tempo.py`), walking bass (chord tones on beats,
   chromatic approach on 4), rootless comping on Charleston/anticipation rhythms, riff/ostinato bass and piano,
   skank, clave/tresillo bass; tensions voiced in the right hand (fixes the dropped b9/#11). Tests: each pattern's
   rules as numbers (like `check_rules_electro`); swung onsets measured in the MIDI; render smoke per texture.
9. **Syncopated text setting** (1.5 d). Per-language stress tolerance under syncopation, function words on weak
   positions, melisma share per style, rhyme on strong beats. Tests: RU and EN lines with pushes and 16th density per
   style.
10. **Modulation and tonicisation** (2 d). Key per section (lead sheet, sidecar, Spec), G0 per section, pivot and
    direct modulation, last-chorus lift; in-key share and cadences read in the local key. Tests: a pivot to V and a
    half-step lift pass; an unprepared key change in mid-line fails.
11. **Odd and mixed meters** (2 d). 5/4, 7/8, 7/4, 9/8 from `meter_groups`; meter per section; patterns per grouping;
    caption words for meters ACE cannot take. Tests: a 5/4 (3+2) and a 7/8 (2+2+3) draft compose, score and render.
12. **Dynamics, articulation, voice types** (1.5 d). Accent and staccato fields in the spec; range per voice type.
    Tests: fields round-trip; ranges per voice gate.
13. **`blues` style and acceptance song** (2 d). Profile, handbook section, brief; one staged blues song composed,
    scored, rendered, covered by ACE; listening pack.
14. **`jazz_standard` style and acceptance song** (2 d). Same.
15. **Modal soul-jazz style and the Umka acceptance song** (2 d). Same, vocal throughout, our own melody, riff and
    chords; the artist's name stays out of filenames and captions.

Total about 33 days. Slices 1-7 are the theory basics (about 16.5 days) and unlock every style; 8 makes them audible;
13-15 are the acceptance runs.

## Fundamentals checklist (what a validator checks once built)

Harmony: every chord gets a function in its local key; an applied chord is followed by its target (or a chain or a
deceptive move); its leading tone rises and its seventh falls; an aug6 resolves outward to V (or V via the cadential
6/4); a Neapolitan goes to V; mixture keeps the function of the chord it replaces; a common-tone chord sits between
two forms of the chord it embellishes; cadences are read at the harmonic arrival; each style names its closing and
open endings; tensions are chord tones by quality; key changes are prepared (pivot) or happen at phrase starts
(direct).

Melody: sung notes are chord tones, style extensions or blue notes, or non-chord tones reached or left by step; the
in-key share counts the local key's mode and the sounding chord; tendency tones (global and applied) resolve;
range per voice; climax placement; groups repeat melody.

Rhythm and meter: stressed syllables on group starts or felt there through an anticipation within the style's offsets
and cap; nothing unstressed on the downbeat; density, short-note share and equal runs within the style's bands;
triplets and pickups expressible; syncopation within the style's band.

Form and text: section templates per style; lines of one melody share chords unless the template varies them
(blues); phrase endings match punctuation under the style's policy; no rest inside a word; held line ends.

## Sources

Saved under `docs/research/sources/2026-12-21-composer-fundamentals/` (raw, text, cards, `fetch-log.jsonl`):
OMT2 parts 4, 5, 7 and 11 (index pages and 20 chapters), Wikipedia pages on the devices, rhythms, meters and genres
listed above, Adams 2009 (MTO 15.5), Toussaint 2005, Witek et al. 2014, Cantaloupe Island lesson pages
(`guitarworld-cantaloupe-changes` is paywalled past the intro; `saxstation-cantaloupe-1`, `schaefer-cantaloupe`).
Failed: Adams 2008 MTO (403), Huron *Sweet Anticipation* MIT Press page (403) and Wikipedia (404), Temperley 1999
(guessed Cambridge URL, 500), learnjazzstandards and jazzstandards Cantaloupe pages (404), UCI Hancock reading (TLS
error). Earlier archives reused: `2026-12-20-music-theory-basics/` (tonicisation, cadences, syncopation),
`2026-12-21-jazz-style/` (Tan, Lustig and Temperley 2019; Temperley 2021; swing studies; jazz harmony).
Web search used once for the Cantaloupe Island pages (results: guitarworld.com, saxstation.com,
sandy-schaefer.squarespace.com).
