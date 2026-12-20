---
status: live
topic: music-generation
---

# How sounds "go somewhere": tension, resolution, cadence, phrase

Notes written 2026-12-20 from the saved sources in `text/` only (no web fetches). Every claim carries the source slug in brackets. Slugs map to `cards/<slug>.json` (URL, fetch date, checksum).

## Read this first: what the sources are and how much to trust them

- **Open Music Theory 2e** (`omt2-*`) is a peer-written, openly licensed college textbook. It is the main source for function, cadences and phrase forms. It describes Western classical common-practice music. It says outright that other music (pop, post-tonal) may close in other ways [omt2-3-02].
- **Wikipedia** (`wiki-*`) is a tertiary source. Useful for definitions and for reporting disputes between theorists. Some statements are tagged "citation needed".
- **IntMus** (`intmus-cadences`) is another open textbook and agrees with OMT on cadence definitions.
- **Larson's musical forces** are known here only through **Hatten's 2012 essay** (`mto-hatten-2012-musical-forces`), which summarises Larson and then extends him. Larson's book itself is not saved.
- **Huron's ITPRA theory** is known only through **two book reviews**: a sympathetic one from a composer's point of view (`mto-aversa-2009-huron-review`) and a hostile one from an anthropologist (`leonardo-zilberg-huron-review`). The book itself is not saved. Neither review defines all five ITPRA stages.
- **Tension source mislabelled.** `zenodo-farbood-modeling-musical-tension` is **not Farbood's paper**. The PDF at that Zenodo URL is *Eileen Wagner, "Cognitive Models of Tonal Tension", 2014*, a 14-page student seminar paper that surveys tension models and cites Farbood (2012) in passing. In addition, `text/zenodo-farbood-modeling-musical-tension.txt` held raw PDF bytes, not text. This agent extracted it with `pdftotext -layout` to `text/zenodo-farbood-modeling-musical-tension.pdftotext.txt`. Everything said below about Farbood is **second-hand, via Wagner**. Treat it as weak evidence. Below, the slug is shortened to [wagner-tension].
- `pmc-navarro-2020-tonal-tension-tis` is a captcha page (failed fetch); it holds no content.

## Harmonic function: three jobs a chord can do

- **Tonic (T)**: stable, "home". In OMT's simple model only I (i in minor) has this job [omt2-libretexts-cadences]. IntMus: tonic-function chords "provide stability and closure" and most contain the tonic note [intmus-cadences].
- **Predominant (PD)**: moves away from tonic towards the dominant. *Strong* predominants (IV, ii; iv and ii° in minor) signal that a dominant is coming soon. *Weak* predominants (iii, vi) usually lead on to a strong one [omt2-libretexts-cadences]. Strong predominants usually have scale degree 4 (*fa*) in the bass and "predict that a dominant chord is on its way" [omt2-4-03]. If both IV and ii appear, ii comes after IV, because ii is a fifth above V, just as V is a fifth above I [omt2-4-03].
- **Dominant (D)**: "a sense of urgency to resolve toward the tonic": V and vii° [omt2-libretexts-cadences]. IntMus calls the dominant the "doorway" through which chords pass on the way to resolution [intmus-cadences]. Adding a seventh (V7) adds dissonance and "strengthens the pull of the V chord toward I" [omt2-4-02].
- Function depends on context; a chord's job can change [intmus-cadences], [wiki-chord-progression].

**Where theorists disagree**
- Which chords count as tonic: OMT says only I [omt2-libretexts-cadences]. Caplin, as quoted on Wikipedia, puts VI in the tonic group and lets III act as a dominant substitute [wiki-diatonic-function].
- The German Riemann school uses T, S (subdominant), D, with "relative" chords (Tp, Sp…). The Viennese and American Roman-numeral school treats each scale degree as its own entity and leans on the descending-fifths cycle I–IV–vii°–iii–vi–ii–V–I. American textbooks blend the two into T / PD / D [wiki-diatonic-function]. Gjerdingen, quoted there, warns that neither is harmony "as it really is" [wiki-diatonic-function].

## The phrase model: T → PD → D → T

- A phrase needs at least tonic and dominant to have "a sense of trajectory". It usually also has a predominant "to heighten the sense of trajectory toward closure". Functions flow left to right (T→PD→D), rarely backwards (D→PD) [omt2-libretexts-cadences].
- Each phrase gets one set of labels, Tb–PD–D–Te (tonic at the beginning, predominant, dominant, tonic at the end). Te is left out if the phrase ends on a half cadence [omt2-4-07].
- Analysis works backwards from the goal: find the cadence, then the strong predominant before it, then how the opening tonic is extended [omt2-4-07]. This is a useful habit for generation too: plan the ending first.
- Simple popular and folk tunes often use only I, IV and V. A common shape is a first phrase I–IV–V–V that ends on an unresolved dominant, "answered" by a similar phrase that resolves to the tonic [wiki-chord-progression]. That is the antecedent–consequent idea in miniature (see *Phrase structure*).

## Cadences: the punctuation marks

A cadence is a melodic and harmonic pattern that marks a goal, "like punctuation marks in literary sentences". Cadences also establish the key [omt2-libretexts-cadences]. A cadence is a place where **melody and harmony agree** on an ending. If only one of them suggests an ending, it is not a cadence [omt2-libretexts-cadences, footnote]. The right chords alone do not make a cadence; "there must be a sense of closure" [wiki-cadence]. Cadences are also shaped by melodic shape, melodic rhythm, harmonic rhythm and metre [intmus-cadences].

| Cadence | Chords | What it feels like | Sources |
|---|---|---|---|
| Perfect authentic (PAC) | V–I, both chords in root position, tonic note (*do*, 1) on top of the final chord | Fully closed, the strongest ending; "achieves complete harmonic and melodic closure" (Caplin) | [omt2-libretexts-cadences], [wiki-cadence], [intmus-cadences] |
| Imperfect authentic (IAC) | V–I, but the melody ends on 3 or 5, or a chord is inverted (or vii° replaces V) | Closed but weaker; sits between a half cadence and a PAC | [omt2-libretexts-cadences], [wiki-cadence] |
| Half (HC) | anything → V; the phrase stops on V | Open, a "question"; "sounds incomplete or suspended… calls for continuation" | [omt2-libretexts-cadences], [wiki-cadence] |
| Deceptive (DC) | V → something other than I, usually vi | Surprise; a "hanging" feeling; used to put off the real ending and extend the music | [wiki-cadence], [intmus-cadences] |
| Plagal | IV–I ("Amen") | Soft close, often added after an authentic cadence | [wiki-cadence], [intmus-cadences] |

Details that matter for generation:
- **Ranking by strength:** PAC > IAC > HC [omt2-libretexts-cadences].
- **How the melody ends in each:** PAC melody re–do (2→1) or ti–do (7→1) over bass sol–do (5→1). IAC melody re–mi (2→3) or sol–sol (5→5). HC melody do–ti (1→7) or mi–re (3→2) over bass do–sol [omt2-libretexts-cadences].
- **Metre:** a cadence whose final note falls on a strong beat (typically the downbeat) is "considered stronger" and more structurally important than one that lands on a weak beat [wiki-cadence].
- **Rhythm:** "the final note of the cadence usually takes more time (a longer note value, or followed by a rest, or both)". This "rhythmic cadence" works even without harmony, as in drum music [wiki-cadence].
- **Test for a real cadence:** a true cadence is followed by a sense of *beginning*, either a new phrase or a repeat of the opening. If the next music continues mid-phrase material, the cadence was evaded [omt2-libretexts-cadences].
- **Deceptive cadences as delay:** in Bach's F-minor prelude a deceptive cadence near the end leads to "a lengthy digression of some dozen bars before reaching resolution on the final (V–I) cadence" [wiki-cadence]. Bach's "Wachet auf" phrase ends deceptively, then is repeated with an authentic ending [wiki-cadence]. A deceptive cadence promises a later authentic one.

**Where theorists disagree**
- Caplin argues that plagal cadences hardly exist in classical-era music: IV–I has no leading tone, so it "cannot confirm a tonality" and usually just extends the tonic [wiki-cadence].
- Caplin, Schmalfeldt and Hepokoski & Darcy class the inverted IAC and the leading-tone IAC as *non-cadential* [wiki-cadence]. Whether a given V6–I counts as an IAC is "open to disagreement" among performers [omt2-libretexts-cadences].
- The gendered terms "masculine/feminine" cadence have been out of use since the mid-1980s; use "metrically accented / unaccented" instead [wiki-cadence].

## Tendency tones and voice leading: the notes that lean

- A **tendency tone** is a note that "tends" to resolve by a semitone up or down [wiki-leading-tone].
- **Leading tone, 7 → 1 (up).** The most common tendency tone. Forte: stop a major scale on its seventh note to feel the "particularly strong attraction" upward. Forte's broader claim is that "the strongest progressions… are by half step" [wiki-leading-tone]. In minor, V must use the raised 7 (*ti*) "to give it momentum toward the tonic" [omt2-libretexts-cadences].
- **4 → 3 (down).** Wikipedia lists scale degree 4 as the other main tendency tone; it "often moves down to" 3 [wiki-voice-leading]. In V7, the seventh of the chord is *fa* (4), and resolving it adds pull toward I [omt2-4-02]. Lerdahl & Krumhansl, quoted in Wagner, name "the powerful attractions of the leading tone to the tonic and the fourth to the third scale degree" as the reason V7→I is the strongest harmonic attraction [wagner-tension].
- **6 → 5 (down).** Wikipedia's descending tendency tones include "a lowered sixth degree (♭6) resolving to the dominant" [wiki-leading-tone]; that is the minor-key case. The saved sources do not separately cover major-key 6→5. Larson's "gravity" supplies a general reason for upper neighbours to fall (see *Larson's three musical forces*).
- **Secondary leading tones:** a raised note borrowed from another key (e.g. ♯4 in C) leans up to the note it temporarily treats as home [wiki-leading-tone], [omt2-4-14].
- **Voice-leading conventions:** melodic lines should be "primarily conjunct (stepwise), avoid leaps that are difficult to sing, approach and follow leaps with movement in the opposite direction, and correctly handle tendency tones" [wiki-voice-leading]. Parts should move to the nearest note (Rameau's "law of the shortest way"). After a leap, interrupt with a step or change direction, which yields "a kind of wave-like melodic line" ("melodic fluency") [wiki-voice-leading].
- A tendency tone may go unresolved only when hidden. The "leading-tone drop" (7 leaps down to 5) is allowed only in an inner voice "to hide the fact that it's not resolving as expected" [omt2-4-02]. In the melody, the top line, it should resolve.

**Disagreement:** Kurth held that thirds carry "latent" tendencies of their own. Dahlhaus argued that the pull comes from harmonic function, root motion or scale context, not from the interval itself [wiki-leading-tone].

## Non-chord tones: small, local tensions

An embellishing tone is usually the middle note of a three-note figure whose outer notes fit the chord. The middle note does not belong to the chord [omt2-4-04]. Most are dissonant (2nds, 4ths, 7ths against the bass) and are "required to resolve to a chord tone in conventional ways": preparation → dissonance → resolution [wiki-nonchord-tone]. The key distinction is whether the dissonance falls on a strong beat (accented) or a weak one (unaccented) [wiki-nonchord-tone].

| Type | Shape | Beat | Sources |
|---|---|---|---|
| Passing tone | step in, step out, same direction | usually weak | [omt2-4-04], [wiki-nonchord-tone] |
| Neighbour tone | step away, step back to the same note | usually weak | [omt2-4-04], [wiki-nonchord-tone] |
| Appoggiatura | **leap in**, step out in the opposite direction ("overshooting" the chord tone) | **strong** | [omt2-4-04], [wiki-nonchord-tone] |
| Escape tone | step in, leap out in the opposite direction | weak | [omt2-4-04] |
| Suspension | a note held over from the previous chord, then resolved **down** by step (4–3, 7–6, 9–8) | **strong** | [omt2-4-04], [wiki-nonchord-tone] |
| Retardation | like a suspension but resolves **up** | strong | [omt2-4-04] |
| Anticipation | a note of the next chord heard early | weak | [omt2-4-04] |

Appoggiaturas and escape tones more often move downward afterwards [omt2-4-04]. Fux: suspensions give a melody "incredible" grace [wiki-nonchord-tone]. Hatten reads a suspension as "repulsion": the clash pushes the dissonant note away by step, and a semitone clash pushes harder than a whole-tone clash [mto-hatten-2012-musical-forces].

**Why this matters for the listener's complaint:** accented non-chord tones put tension *on* the beat and release it right after. They give a melody small leans and sighs inside a phrase. A melody made only of chord tones on beats has no such local pulls.

## Phrase structure

- **A phrase** is "a relatively complete thought that exhibits trajectory toward a goal, arriving at a sense of closure". "Relatively complete" means it has a beginning, middle and end. In tonal music the goal is almost always a cadence (PAC, IAC or HC) [omt2-3-01], [omt2-3-02]. Edward Cone: "initial downbeat, a period of motion, and a point of arrival marked by a cadential downbeat" [wiki-phrase-music]. A phrase segment that does not end with a cadence "is not a phrase" [wiki-phrase-music].
- **Length:** phrases of 4, 8 or 16 bars are common [omt2-3-02], [wiki-phrase-music]. Unless the tempo is slow, two-bar phrases are uncommon. Students "mark too many cadences" [omt2-libretexts-cadences]. At the smallest level, a phrase is shaped by "a long final note and a breathing space" [wiki-musical-form].
- **Ideas and motives:** ideas are short units (often 2 bars) that carry the motive [omt2-3-01]. A motive is short and recurs, often transformed by augmentation, inversion, sequence, embellishment and so on [omt2-3-01].

### The sentence (one phrase)

- **Presentation** = a basic idea plus its (often varied) repetition, usually beginning on tonic. **Continuation** = less stable; marked by *fragmentation* (shorter units), faster rhythm, sequence and faster chord changes; it "always drive[s] toward a cadence" [omt2-3-02].
- The continuation is as long as the presentation or longer, rarely shorter [omt2-3-02].
- Archetype: 4 or 8 bars, presentation + continuation with fragmentation, ending in a cadence [omt2-3-02].

### The period (two phrases)

- **Antecedent** ends with a weaker cadence, most often a half cadence. **Consequent** usually starts like the antecedent and ends with a *stronger* cadence, most often a PAC [omt2-3-02], [wiki-phrase-music]. This is the "question and answer" effect [omt2-3-02]. Mozart's Romanze and Beethoven's Op. 130 Presto show the HC-then-AC pairing [wiki-cadence].
- **Repeated phrase:** both phrases end the same way, so the second does not "answer" the first [omt2-3-02].
- **Compound period:** two sentences in antecedent–consequent relation [omt2-3-02].
- Phrases that fit no archetype are "just as common" in the repertoire [omt2-3-02].

### Why a phrase with no cadence sounds unfinished

- By definition a phrase is a thought that arrives at closure, and closure is "most often signaled by a cadence" [omt2-3-01]. Without a goal there is no trajectory; the phrase model needs at least D→T or an ending on V to have direction [omt2-libretexts-cadences].
- Listening studies define tension as how "unfinished" the music would sound if it stopped at that point. Participants were told that strong tension at the end of a fragment "evokes the feeling that there must be a continuation", and low tension that "the sequence could naturally stop" [wagner-tension, citing Melo & Wiggins 2003 and Bigand & Parncutt 1999]. A phrase that stops on an unstable degree or chord is heard, quite literally, as tense and incomplete.
- Meyer, quoted by Hatten: uniform patterns (e.g. sequences) build "a strong internal momentum". For closure to convince, "a marked, unequivocal break in process is needed", typically "a skip followed by a change in the direction of the motion" [mto-hatten-2012-musical-forces]. A melody that just keeps doing the same thing and stops does not close; it gets cut off.
- Hatten lists "braking" devices that prepare an arrival: decrescendo, ritardando, **durational expansion**, motivic liquidation (gradually stripping the motive away), anticipation and hemiola [mto-hatten-2012-musical-forces]. A phrase that hits its last note at full speed and stops has not braked.

## Larson's three musical forces (via Hatten)

Definitions as Hatten restates them [mto-hatten-2012-musical-forces]:
- **Musical gravity**: "the tendency to descend to a stable platform (stability here determined by tonal context)".
- **Musical magnetism**: "the tendency to move in either direction to the closest stable pitch" in the scale. Pull grows as the distance shrinks (a semitone pulls harder than a whole tone) and with the stability of the target. Hatten adds that a chromatic F♯ in C goes to G, not F, because G is more stable.
- **Musical inertia**: "the tendency of a given state, process, or patterning to continue" (keep stepping the same way, keep the same rhythm).

How they interact [mto-hatten-2012-musical-forces]:
- They can add up or cancel out. In C major, 4→3 is driven by both gravity and magnetism. Going on to 2 and 1 follows inertia and gravity. Going past 1 to 7 is inertia overshooting, and magnetism then pulls 7 back up to 1.
- The "platform" moves with the harmony: if the implied chord root moves from C to F, the gravitational target moves too.
- Larson's summary claim: experienced listeners expect "melodic completions" in which the three forces "create simple closed shapes".
- Metre also has gravity: each downbeat re-establishes a felt "down".

Hatten's additions and objections (his own views, not Larson's):
- The three forces cannot explain an **upward leap**, which goes against all three. Hearing one makes the listener infer an *agent* putting in energy. "An isolated upward leap… clearly loses its initial momentum if it does not produce another leap in the same direction."
- Inertia supplies no energy of its own. **Momentum** comes from an agent's earlier effort and fades unless kept up ("winding down").
- He adds analogues of **friction** (a held pedal note dragging against a rising line) and **repulsion** (a suspension's dissonance pushing a note away).

**Evidence level:** Hatten says Larson gathered "converging evidence" and wrote rules as algorithms that predict listener completions. None of that data is in the saved sources. Treat the forces as a well-regarded metaphor with some (unseen) empirical support.

## Huron's ITPRA and the role of prediction (via reviews)

- ITPRA = five responses to an expected event: **Imagination, Tension, Prediction, Reaction, Appraisal** [mto-aversa-2009-huron-review, footnote 1]. Neither saved review defines each stage. The standard reading (imagining outcomes before the event; tension as arousal just before it; the prediction response as reward for guessing right; reaction as a fast reflex to the event; appraisal as slower conscious evaluation) comes **from general knowledge, not from these files**. Check it against the book before relying on it.
- The core idea: accurate prediction is useful for survival, so the brain rewards it. Huron calls the reward for a correct guess the "prediction response", which the expectation literature treats as the "primary affect" (Mandler) [mto-aversa-2009-huron-review].
- **Prediction effect, not exposure effect:** familiar music pleases because the brain rewards itself for predicting it correctly. Huron's evidence: the dominant chord occurs more often than the tonic in Western music, yet listeners enjoy the tonic more because it is more *predictable* [mto-aversa-2009-huron-review].
- **The limit:** predicting a very likely event (e.g. a leading tone resolving by step) gives only "modest satisfaction". Good music balances predictability against surprise [mto-aversa-2009-huron-review].
- **Four kinds of expectation** run in parallel [mto-aversa-2009-huron-review]:
  - *schematic*: style-wide habits absorbed by listening, e.g. V–IV is surprising in baroque music and ordinary in reggae;
  - *veridical*: knowing this particular piece;
  - *conscious*: knowledge from outside the music (e.g. a programme note);
  - *dynamic*: expectations built up inside the piece as it plays, through repetition of themes, motives, ostinatos and sequences.
- A schematically deceptive cadence still sounds deceptive even when you know it is coming [mto-aversa-2009-huron-review].
- Huron names typical predictable events: "a descending line continuing to descend or a melodic leap followed by a step in the opposite direction" [mto-aversa-2009-huron-review].
- **Markers:** to give a piece a recognisable identity, repeat distinctive patterns often and introduce them soon after the piece begins [mto-aversa-2009-huron-review, quoting Huron p. 265].
- Tension in Huron's sense is anticipation that ends in a positively valued prediction response. There are two kinds of uncertainty: about **when** the expected event comes, and about **what** it will be [wagner-tension, citing Huron 2006].
- **Weakness and dispute:** Zilberg argues that Huron's claim to universality rests on statistics from Western tonal music, ignores the anthropological literature, and defines "schema" only cursorily in chapter 11 [leonardo-zilberg-huron-review]. For Western popular song this objection matters little, but it does mean "what listeners expect" is learned from a style, not innate.

## What makes music feel tense (tension research)

All via [wagner-tension], a student survey paper (see *Read this first*):
- **Factors named in the literature:** dynamics, timbre, melodic contour, harmony, tonality, repetition, phrase structure, note density, pitch height, loudness, onset frequency and tempo. The last four are attributed to Farbood (2012).
- **Farbood (2012), second-hand:** a web study using drawn "tension shapes". Responses correlated strongly with pitch contour, "despite the efforts of the experimenters". Musicians were more sensitive than non-musicians to harmony, tempo, onset frequency and dynamics, but not to pitch height. Wagner does not report Farbood's model equations or effect sizes. **Farbood's actual model is not in the saved corpus.**
- **Harmony:** Bigand et al. (1996) found that tension falls as a chord's importance in the key rises. Minor chords were heard as more tense than major, seventh chords more than triads, and larger melodic movement between chords raised tension. Lerdahl & Krumhansl's tonal-pitch-space model fits listener ratings well, and listeners hear tension *hierarchically* (across the whole phrase) more than chord to chord.
- **Melody-level cues:** an unstable note was rated more tense when it was not followed by a nearby stable note ("melodic anchoring", Bharucha). Larger pitch distance between an unstable note and its resolution makes a worse resolution.
- **Interactions:** when several parameters intensify at once, only the strongest drives the rating (Granot & Eitan 2011). Dynamics affected all listeners, register only non-musicians, and pitch contour only musicians. Rising sequences sounded more tense than falling ones only when they also sped up.
- **Disputes:**
  - Is tension sensory (roughness, bottom-up) or cognitive (tonal hierarchy, top-down)? Bigand et al. found the cognitive account fits better; Pressnitzer et al. found that roughness matters.
  - Global versus local: Bigand & Parncutt (1999) found that local cadences dominate and hierarchy adds nothing; Lerdahl & Krumhansl (2007) found the reverse.
  - Studies defined "tension" differently for participants, which confounds comparisons.
  - Consistent agreement across ages and training suggests a shared intuitive notion, but training and culture still shift the ratings.

## Tonicization and modulation: moving the goal

- **Tonicization**: briefly making a non-tonic chord sound like a temporary home by putting its own dominant (V/x) or leading-tone chord (vii°/x) in front of it. Chromatic notes, especially raised ones, are the signal [omt2-4-14], [wiki-tonicization]. "A secondary dominant is like a miniature modulation" [wiki-tonicization]. Only major and minor chords can be tonicized [omt2-4-14], [wiki-tonicization]. A tonicized deceptive motion (V → vii°/vi → vi) "draws our attention even more to the absence of the expected tonic" [omt2-4-14].
- **Modulation**: a longer-term change of home key. Cadences establish keys, so a new key counts as established when a cadence confirms it and the music carries on in it [omt2-4-15]. As a rule of thumb, a new tonic held for less than a phrase is a tonicization; held longer, it is a modulation [wiki-tonicization], [wiki-modulation-music].
- **How:** direct (abrupt, usually at phrase boundaries) or via a pivot chord that belongs to both keys. The best pivots are predominants in both keys. The most common targets are I→V and I→vi in major, i→III and i→v in minor [omt2-4-15], [wiki-modulation-music].
- **Timing:** "Our ears tend to need time to adjust to hearing a new key." Do not cadence too soon after the pivot. A deceptive cadence followed by a retried, successful cadence helps settle the new key [omt2-4-15].
- **Function in a piece:** modulations "articulate or create the structure" of a piece [wiki-modulation-music]. A tonicization or modulation sets a new, nearer goal; returning home and cadencing there resolves the larger arc (cf. the sonata recapitulation in the tonic [wiki-musical-form]).
- **Disagreement:** tonicization and modulation sit on a spectrum. "Some people's ears seem to more willingly accept key changes than others" [omt2-4-15], [wiki-tonicization].

## Diagnosis rules for a melody that "does not know where it is going"

Context: a listener rated simple song melodies and complained that notes end abruptly, phrases sound unfinished, and the melody does not know where it is going. Below are concrete rules a script can check on a symbolic melody (MIDI or notes with beats, plus a key and, where available, chord labels), each tied to a source. **Strength** says how well the source supports the rule.

### Endings of phrases (unfinished phrases, abrupt endings)

1. **Every phrase ends with a cadence.** For each detected phrase, the final melody note and the chord under it form a cadence pattern:
   - authentic: V(7)→I with the melody ending on 1 or 3;
   - half: ending on V with the melody on 2, 7 or 5.

   Flag phrases that end on a non-chord tone, or on 4 or 6 over any chord. [omt2-3-01], [omt2-3-02], [omt2-libretexts-cadences]. Strength: high for classical; [omt2-3-02] warns that pop may close by other means.
2. **Melody and harmony end together.** At a phrase end the melody's arrival and the harmony's arrival (V or I) fall on the same beat. If only one of them ends, it is not a cadence [omt2-libretexts-cadences, footnote]. Check: the onset of the phrase-final melody note lies within one beat of the cadential chord change.
3. **The phrase-final note lands on a strong beat.** It falls on beat 1 (or beat 3 in 4/4). Metrically accented cadences are stronger [wiki-cadence]. Cone: a phrase ends at "a cadential downbeat" [wiki-phrase-music]. Strength: high.
4. **The phrase-final note is long, or followed by a rest.** Rule of thumb for checking: final note duration ≥ 2× the median note duration of that phrase, and/or a rest before the next phrase. [wiki-cadence] (rhythmic cadence: "the final note… usually takes more time"); [wiki-musical-form] ("a long final note and a breathing space"). The 2× threshold is this agent's operationalisation, not from a source. This rule speaks directly to "notes end abruptly".
5. **Braking before the arrival.** In the bar before the cadence, look for at least one of: longer note values than the phrase average, a ritardando, a decrescendo, or a thinned-out (liquidated) motive. Hatten lists these as the ways an arrival is "braked" [mto-hatten-2012-musical-forces]. Strength: medium (an interpretive essay, but it matches standard practice).
6. **Break the pattern before closing.** If the last 4 or more notes before the phrase end form a uniform sequence or repeated figure, closure is weak unless a skip plus a change of direction breaks it [mto-hatten-2012-musical-forces, quoting Meyer 1973]. Check: a contour or interval-pattern repetition count over the last N notes.
7. **The final cadence of the song is a PAC:**
   - last melody note = scale degree 1, on a strong beat, long;
   - approached by step from 2 (re–do) or 7 (ti–do);
   - over V(7)→I in root position (bass 5→1).

   [omt2-libretexts-cadences], [wiki-cadence], [intmus-cadences]. Strength: high. Ending on 3 gives an IAC (weaker), ending on 5 or over V gives an HC (open).
8. **Don't end the song on a half or deceptive cadence.** A half cadence "calls for continuation" [wiki-cadence]. A deceptive cadence is a delay that should be followed by a successful authentic cadence [wiki-cadence], [omt2-4-15]. Check: the last cadence in the song is authentic, and every deceptive cadence is followed by an authentic cadence in the same key within the next phrase or two.
9. **After a cadence, something begins.** The next phrase starts with new material or a restatement of a phrase opening, not more of the middle. Otherwise the "cadence" was not one [omt2-libretexts-cadences]. Check: the motif following a cadence matches a phrase-opening motif or is new.

### Direction within a phrase ("doesn't know where it is going")

10. **Each phrase follows T → (PD) → D → T or T → … → D.** No D→PD backtrack right before the cadence, and a strong predominant (IV or ii, bass on 4) just before the cadential dominant [omt2-libretexts-cadences], [omt2-4-07], [omt2-4-03]. Check on chord labels. Strength: high (classical); pop loops such as I–V–vi–IV follow other habits [wiki-chord-progression], [mto-aversa-2009-huron-review] (genre schemas).
11. **Phrase lengths are regular and not too short.** Phrases of 4 or 8 bars (16 for slow songs). Two-bar "phrases" at normal tempo are usually fragments [omt2-3-02], [omt2-libretexts-cadences], [wiki-phrase-music]. Check: the spacing between detected cadences. "Sounds like abrupt words rather than full phrases" fits cadence-like stops every 1–2 bars.
12. **Pair phrases as question and answer.** In a two-phrase group, the first ends weaker (HC or IAC) and the second stronger (PAC), and the second begins like the first [omt2-3-02], [wiki-phrase-music], [wiki-chord-progression] (I–IV–V–V answered by a phrase ending on I). Check: cadence-strength order PAC > IAC > HC across each pair; the opening motif of phrase 2 matches phrase 1. Flag pairs where both end weak (two questions, no answer) or both end with PAC too early.
13. **Sentence shape within a phrase.** First half = a basic idea plus its varied repeat. Second half = shorter units, faster rhythm or faster chord changes, ending at the cadence. The second half is not shorter than the first [omt2-3-02]. Check: repetition of a 1–2-bar idea in bars 1–4; shorter repeated units or a higher note density in bars 5–8.
14. **Resolve tendency tones in the melody.** Every melodic 7 goes to 1 next (especially at phrase ends). A 4 over V7 goes to 3. In minor, ♭6 goes to 5 [wiki-leading-tone], [wiki-voice-leading], [omt2-4-02], [wagner-tension] (Lerdahl & Krumhansl attraction). Check: count unresolved 7s and 4s; weight them heavily at phrase ends. (6→5 in major is a gravity tendency [mto-hatten-2012-musical-forces], not stated as a rule in these sources.)
15. **Leaps are recovered by step in the opposite direction.** After any leap larger than a 3rd, the next interval is a step (or small interval) in the opposite direction. The melody is mostly stepwise [wiki-voice-leading], [mto-aversa-2009-huron-review] (Huron's "melodic leap followed by a step in the opposite direction"). Hatten: an isolated upward leap loses momentum unless it is followed up [mto-hatten-2012-musical-forces]. Check: the share of leaps that are recovered, and the share of stepwise intervals.
16. **Phrase endings descend to a stable note.** The approach to a phrase-final note is mostly falling, landing on 1, 3 or 5 (gravity and magnetism) [mto-hatten-2012-musical-forces]. A cadence is etymologically "a falling" [wiki-cadence]. Check: the contour slope over the last 3–4 notes of each phrase and the scale degree of the final note. Strength: medium (Larson's metaphor plus common practice; rising endings exist).
17. **Dissonances resolve by step.** Every non-chord tone resolves by step to a chord tone. Accented ones (appoggiatura, suspension) resolve down on the next weaker beat [omt2-4-04], [wiki-nonchord-tone]. Check: a non-chord tone followed by a leap (other than an escape tone) is flagged. A melody with no accented non-chord tones at all may sound plain ("a bit on the simple side"). That last point is this agent's inference, not a sourced finding.
18. **Repeat a distinctive motive early and often.** Listeners follow a piece through dynamic expectations built by repetition. "Markers" should be distinctive patterns, repeated frequently and introduced soon after the start [mto-aversa-2009-huron-review]. Check: the top 1–2-bar motif recurs (exactly or transposed) at least 2–3 times per section, the first time within the opening phrase. Strength: medium-high (Huron via a review).
19. **Keep surprise small and placed.** Fully predictable continuations give only "modest satisfaction"; too many surprises sound random [mto-aversa-2009-huron-review]. Practical form: at most one deviation (a deceptive cadence, a tonicization, an unexpected leap) per phrase pair, placed before the final cadence and resolved afterwards. The quota is this agent's operationalisation.
20. **If you leave home, cadence back home.** Any tonicization resolves to its target chord. A modulation is confirmed by a cadence in the new key. The final cadence is in the home key [omt2-4-14], [omt2-4-15], [wiki-modulation-music]. Check: key of the final cadence = key of the opening.

### Rules asked for but not supported by these sources

- **"Climax about two-thirds of the way through."** Not in any saved source. The only related line is that phrases show "climax and repose" [wiki-musical-form]. The tension studies show tension rising towards a resolution but give no placement ratio [wagner-tension]. Treat it as folk wisdom until a source is saved (e.g. a melody-writing textbook or a corpus study of where melodic peaks fall).
- **Gap-fill / post-skip reversal as an empirical law.** Supported only as a convention [wiki-voice-leading] and as Huron's example of a predictable event [mto-aversa-2009-huron-review]. The corpus statistics behind it are not saved.

### Mapping to the listener's report card

- "Notes end abruptly / ends too abruptly" → rules 3, 4, 5, 7 (long final note on a downbeat, braking, PAC at the very end).
- "Sounds like abrupt words rather than full phrases" → rules 4, 11, 13 (phrases too short, no continuation drive, stops not shaped as cadences).
- "Sentences seem unfinished / melody does not know where it is going" → rules 1, 2, 6, 10, 12, 14, 16 (a goal for each phrase, question–answer pairing, tendency tones resolved, falling approach to a stable note).
- "A bit on the simple side" → rules 17, 18, 19 (local tension from accented non-chord tones, motivic repetition and variation, measured surprise). Somberness (mode, tempo, register) is outside the scope of these notes.
