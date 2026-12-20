# The key note (tonic): what it is and why one note feels like home

Reading notes for a plain-language summary. Every claim carries the slug of the saved source it comes from, in brackets. Slugs refer to files in `text/` of this folder; `[yust]` refers to `../2026-12-20-music-theory/web/text/yust-tonaldist.txt` (earlier archive). Where I add my own arithmetic or inference, it is marked **(derived)**. Weak evidence and disagreements are flagged as **Caveat** and **Disagreement**.

Sources read: parncutt-2011-tonic (the whole paper, tables, conclusions), wiki-tonality, wiki-tonic-music, wiki-key-music, wiki-consonance-and-dissonance, wiki-harmonic-series-music, wiki-leading-tone, wiki-dominant-music, wiki-minor-scale (the minor-variants part), yust.

## The short version

- In most Western music one note, the **tonic**, sounds like the place where the music is "at rest". Pieces usually end on it, and other notes are heard in relation to it [wiki-tonic-music] [wiki-key-music].
- Nobody has a single proven explanation. There are four families of explanation, and the main source (Parncutt) argues that they are not rivals but steps in one historical chain:
  1. **Physics of the sound itself** (harmonic series, roughness): it makes some intervals smooth and some notes sound like the "root" of a chord.
  2. **Statistics**: the tonic and its chord are the notes heard most often and at phrase endings, and listeners absorb those frequencies.
  3. **Learned patterns**: listeners know typical progressions (especially dominant chord to tonic chord) and expect them.
  4. **History**: over the 13th to 17th centuries, composers in Europe adjusted their music by ear until note frequencies matched how the tonic chord sounds; we inherited the result [parncutt-2011-tonic].
- Parncutt's central claim: in major/minor music the "home" is really a **chord** (the tonic triad, e.g. C–E–G), not a single note. The "how well does each note fit" ratings that listeners give closely match how strongly each pitch is *heard inside* the tonic chord (correlation about .95) [parncutt-2011-tonic].
- The **pull** toward home is strongest from the note one semitone below it (the **leading tone**, B→C in C major) and from the **dominant chord** (G or G7 in C), whose tense interval B–F resolves onto the home chord [wiki-leading-tone] [wiki-dominant-music] [wiki-consonance-and-dissonance].

## What tonality and a tonic are

- **Tonality** = the perceived key or mode of a piece; it centres on a tonic note and tonic chord, where the piece is most stable [wiki-tonality].
- Parncutt's working definition: tonality is "the tendency for some tones to act as psychological reference points for other tones"; the more stable a tone is heard to be, the more it serves as a reference [parncutt-2011-tonic].
- The word has at least eight distinct senses, some mutually exclusive [wiki-tonality]. Two main ones:
  - **narrow**: the major/minor system of roughly 1600–1900 ("common-practice", "harmonic", "functional" tonality) [wiki-tonality] [parncutt-2011-tonic];
  - **broad**: any systematic organisation of pitch in any culture (medieval modes, Arabic maqam, Indian raga, Indonesian slendro/pelog) [wiki-tonality].
- **Tonic**: the starting note or chord of a key. Scales are named after it (C major's tonic is C). In movable-do solfège it is "do" [wiki-tonic-music].
- A **key** = tonic + mode (major or minor), so there are 12 × 2 = 24 keys [wiki-key-music]. Music in a key uses that scale's seven notes (diatonic) more often than the other five (chromatic), and "almost always" ends on the tonic [wiki-key-music].
- The key signature does **not** tell you the tonic: C major and A minor share a signature (no sharps/flats) but have different tonics [wiki-key-music] [wiki-tonic-music].
- The tonic plays four roles: main goal note, starting event, generator of the other tones, and the stable centre that neutralises the tension between dominant and subdominant [wiki-tonic-music].
- Tonic ≠ root. The root is the note a chord is built on; the tonic is the root of the tonic chord only, not of other chords [wiki-tonic-music].
- "Stable" in this literature means: a note that gives a feeling of closure when it ends a passage; "unstable" means a note that tends to move [parncutt-2011-tonic].
- Not all music has a clear key: Chopin Prelude op. 28 no. 2, Wagner's Tristan, and Schoenberg's atonal works are examples [wiki-key-music]. Debussy's Faune prelude has a "centre" without classical dominant-based tonality ("centricity") [wiki-tonic-music].

## The measured "home-ness" of each note: the Krumhansl–Kessler profile

The key empirical result everything else tries to explain.

- **Method (probe tone).** Play listeners something that sets up a key (a scale, a chord, a cadence), then a single "probe" note, and ask how well it fits, on a 1–7 scale. Repeat for all 12 notes. Krumhansl & Shepard (1979) used scales; Krumhansl & Kessler (1982) used chords and chord progressions [parncutt-2011-tonic].
- **Values** (mean fit rating, 1–7; chroma = semitones above the tonic; C major / C minor shown as an example) [parncutt-2011-tonic, Table 1]:

| semitones above tonic | note in C | major-key rating | note in C minor | minor-key rating |
|---|---|---|---|---|
| 0 | C (tonic) | **6.35** | C | **6.33** |
| 1 | C♯/D♭ | 2.23 | D♭ | 2.68 |
| 2 | D | 3.48 | D | 3.52 |
| 3 | E♭ | 2.33 | E♭ (minor 3rd) | **5.38** |
| 4 | E (major 3rd) | **4.38** | E | 2.60 |
| 5 | F | 4.09 | F | 3.53 |
| 6 | F♯ | 2.52 | F♯ | 2.54 |
| 7 | G (5th) | **5.19** | G | **4.75** |
| 8 | A♭ | 2.39 | A♭ | 3.98 |
| 9 | A | 3.66 | A | 2.69 |
| 10 | B♭ | 2.29 | B♭ | 3.34 |
| 11 | B (leading tone) | 2.88 | B | 3.17 |

- **Reading it.** Tonic highest; then the other two notes of the tonic chord (5th and 3rd); then the remaining scale notes (2, 4, 6); then the leading tone; then the five non-scale notes [parncutt-2011-tonic]. This is just the music-theory hierarchy, now in numbers [parncutt-2011-tonic].
- Lerdahl's "tonal pitch space" states the same hierarchy as five nested levels: {1}, {1,5}, {1,3,5}, the 7-note scale, the 12-note chromatic scale [parncutt-2011-tonic].
- **Surprise in minor:** the 3rd (E♭, 5.38) rates higher than the 5th (G, 4.75). Music theory would not predict that [parncutt-2011-tonic].
  - **Caveat:** this may be an artefact of the special "octave-complex" (Shepard) tones used. Steinke et al. (1993, 1997/98) replicated it with the same kind of tones; Budrys & Ambrazevičius (2008), using ordinary harmonic tones with chords in root position, did not [parncutt-2011-tonic].
- **Robustness.** The profiles replicate with Bach chorales (Thompson 1986) and with simple melodies and IV–V–I progressions (Steinke et al., 100 listeners). Listeners with low, moderate and high training gave strongly correlated results; the main difference was that musicians used a wider range of ratings (more confident) [parncutt-2011-tonic]. They became regarded as "the most concise, robust and parsimonious psychological representations of major-minor tonality" [parncutt-2011-tonic].
- **Limits.** The profiles are static: they say nothing about chord progressions or voice leading, which are how keys are actually recognised in real time [parncutt-2011-tonic]. Their exact shape depends on the stimulus (tone type, melody vs chords) and on the listeners' experience [parncutt-2011-tonic]. The probe-tone task also pushes listeners to treat the probe as a phrase ending (Aarden 2003) [parncutt-2011-tonic], and probe-tone data lean systematically toward the subdominant side compared with note counts from real music, probably because the probe comes *after* the context [yust].
- **Caveat on the word "stability":** the instructions never mention stability; listeners rate "fit". Calling it stability is an interpretation [parncutt-2011-tonic].

## Competing explanations of why one note is home

### Harmonic series and "the root of the overtone pattern"

- **The physics.** A pitched sound (string, voice, wind) contains many frequencies at the same time: the fundamental f plus 2f, 3f, 4f, 5f… (the harmonic series). We usually hear the whole bundle as one note at the fundamental's pitch [wiki-harmonic-series-music].
- Folded into one octave, the low harmonics give musical intervals [wiki-harmonic-series-music]:
  - 2:1 octave (same note name),
  - 3:2 perfect fifth (G above C; +2 cents vs the piano),
  - 4:3 perfect fourth,
  - 5:4 major third (E; −14 cents vs the piano),
  - 6:5 minor third (between harmonics 5 and 6),
  - 7:4 ≈ minor seventh (−31 cents),
  - 9:8 major second, 15:8 major seventh (−12 cents).
- **Missing fundamental (virtual pitch).** If a few tones form part of a harmonic series, the brain tends to hear the pitch of that series' fundamental *even when it is not physically present* [wiki-harmonic-series-music]. Terhardt's theory: most pitches we hear are such "virtual pitches", and their strength depends on how many audible components fit the pattern above them, with low harmonics counting most [parncutt-2011-tonic].
- **Why this points to a home note.** In any interval, the note that could be the fundamental of the pair sounds like the "root":
  - in a fifth C–G, G is harmonic 3 of C, so C is heard as the root. This makes the fifth *directional*: it points to its lower note [parncutt-2011-tonic].
  - That explains a puzzle in note counts: in major-key melodies the 5th scale degree is actually *more* frequent than the tonic, yet the tonic is heard as more stable, because of "the strong root-supporting function of the P5 interval" [parncutt-2011-tonic].
  - A major triad C–E–G lines up with harmonics 4:5:6 of C **(derived from the ratios above)**, so C is a strong, unambiguous root. The minor triad fits the series less neatly; its third is almost as salient as its root [parncutt-2011-tonic].
- **Root-support weights** used by Parncutt to compute how strongly each pitch is heard in a chord: unison/octave 10, fifth 5, major third 3, minor seventh 2, major second 1, minor third 0. These are the harmonic-series intervals above a root, weighted so that lower harmonics count more [parncutt-2011-tonic].
- **History of the idea.** Rameau (1722) first tried to explain harmony from acoustics, with the triad and its inversions as the unit; he realised a chord root can be implied rather than sounded and grounded it in the corps sonore (the harmonic series) [wiki-tonality] [parncutt-2011-tonic]. Since Helmholtz (1862) many theorists have held that scales and tonality arise from natural overtones [wiki-tonality].
- **Disagreement / caveats:**
  - Dahlhaus: the first 20 harmonics include "everything from the octave to the quarter tone … The natural-tone-row justifies everything, that means, nothing" [wiki-harmonic-series-music].
  - The equal-tempered piano differs from the series, especially at harmonics 7, 11 and 13 [wiki-harmonic-series-music]. Performers' tuning deviates from both pure and Pythagorean ratios by more than the differences between those theories (e.g. a major third is 386 cents pure vs 408 Pythagorean) [parncutt-2011-tonic]. So Parncutt rejects explanations built on exact whole-number ratios and uses the harmonic series only "indirectly and approximately", as a pattern we learn from voices and other everyday sounds [parncutt-2011-tonic].
  - Perle: tonality is not a matter of a "natural" overtone-derived hierarchy [wiki-tonality].
  - The harmonic-series page's statements about which modes are "consonant with the first N harmonics" carry "citation needed" tags [wiki-harmonic-series-music]. Weak.

### Roughness and consonance (Helmholtz; Plomp–Levelt)

- **Roughness.** Two close frequencies interfere and the loudness wobbles. Below about 20 wobbles per second you hear **beating**; from about 20 up to 75–150 per second you hear **roughness**; faster than that the roughness fades and you hear separate pitches [wiki-consonance-and-dissonance]. This is explained by frequency components falling in the same "critical band" (auditory filter) of the ear [wiki-consonance-and-dissonance].
- Helmholtz's view: dissonance is the amount of beating between partials; consonance comes from partials that coincide. Octaves are highly consonant because the upper note's partials are also partials of the lower note [wiki-consonance-and-dissonance]. Terhardt calls this "sensory dissonance" [wiki-consonance-and-dissonance].
- Consonance depends on timbre as well as interval. You can make an interval more or less consonant by aligning or mis-aligning the partials [wiki-consonance-and-dissonance]. Bells and other idiophones have inharmonic partials; on a carillon the minor third and tritone count as consonant and the major third and sixth as dissonant [wiki-consonance-and-dissonance].
- **Plomp–Levelt:** in the saved material it appears only as a citation (Levelt & Plomp 1964, "The Appreciation of Musical Intervals") in the consonance article's psychoacoustics section. The saved texts do **not** give its curve or numbers. If the summary needs the Plomp–Levelt dissonance curve, fetch a primary source.
- Standard Western classification [wiki-consonance-and-dissonance]:
  - perfect consonances: unison, octave, fourth, fifth;
  - imperfect consonances: thirds and sixths;
  - dissonances: seconds, sevenths, tritone.
- Terhardt's two-part consonance, used by Parncutt: **fusion** (sounding like one tone) plus **absence of roughness** [parncutt-2011-tonic].
- **Why major and minor triads in particular.** Of the 19 possible three-note chord types in the 12-note scale, only the major and minor triads both (a) contain a fifth/fourth, which gives fusion and a clear root, and (b) avoid seconds and sevenths, the roughest intervals. No four-note chord can do both [parncutt-2011-tonic]. Parncutt calls this simple argument enough to make more speculative explanations (harmonic dualism) "redundant" [parncutt-2011-tonic].
- **Why roughness alone cannot explain the tonic:**
  - Krumhansl compared the profiles with six consonance models; correlations ranged from .38 to .83 (mean .61) [parncutt-2011-tonic].
  - The comparison mixes up intervals and scale steps [parncutt-2011-tonic].
  - Smoothness is **not directional**: a fifth is equally smooth for both of its notes, so it cannot say why 1 beats 5 [parncutt-2011-tonic].
  - Consonance of an interval cannot explain major vs minor keys. The major third is a consonant interval, yet that note is unstable in a minor key [parncutt-2011-tonic].
- **Smith (1997), consonance through history.** Smith builds the scale one note at a time, always adding the note least dissonant with what is already there. The fifth comes first (its root becomes 1), then the third gives the triad, then C6 (major) or Cm7 (minor), then the rest of the scale. On this account consonance drives how often notes are used, and frequency of use drives felt stability. It correlates .91 (major) and .89 (minor) with the profiles [parncutt-2011-tonic].
  - **Disagreement:** Parncutt finds Smith's order of steps historically wrong. Smith predicts added-sixth and minor-seventh chords before the dominant seventh, but in the 18th and 19th centuries the dominant seventh was the commoner of them. Parncutt still allows that both models may be partly right [parncutt-2011-tonic].
- **Cultural side:** several traditions deliberately seek roughness: Bosnian ganga singing, the Indian tambura drone, the Middle Eastern mijwiz, Indonesian gamelan [wiki-consonance-and-dissonance]. In musical (as opposed to acoustic) usage, "dissonant" is often a matter of style: a major second is dissonant in Bach but can be consonant in Debussy [wiki-consonance-and-dissonance].

### Statistical learning: frequency of occurrence

- Krumhansl & Kessler's own conclusion: the profiles do not ultimately rest on universal physiology. They depend mainly on how often each note occurs in the music listeners have heard, a kind of long-term memory [parncutt-2011-tonic]. Important notes are also emphasised by length, metrical stress, and position at phrase starts and ends [parncutt-2011-tonic].
- **Evidence for** [parncutt-2011-tonic]:
  - Note counts in 18th–19th-century vocal music correlate with the profiles. So do counts in jazz improvisations (Järvinen 1995).
  - Duration may matter more than the number of notes (Lantz & Cuddy).
  - More stable notes are doubled more often in four-part chords (Huron 1993).
  - Oram & Cuddy (1995) controlled note frequencies in unfamiliar sequences. Trained listeners' ratings combined the frequencies they had just heard (bottom-up) with the major/minor profiles they already knew (top-down).
  - Listeners picked up note and transition statistics of Finnish spiritual folk hymns (Krumhansl et al. 1999).
  - The mechanism is said to be analogous to statistical learning in language (Saffran et al. 1996); a self-organising neural network model exists (Tillmann, Bharucha & Bigand 2000).
  - Sensitivity to tonality is greatest in the central pitch range (Russo et al. 2007).
- **Short-term memory part.** Butler (1989): just counting the notes in Krumhansl & Kessler's own stimulus chords already reproduces the profiles (r = .91 major, .90 minor). So much of the profile is "already present in the notation of typical cadential progressions" [parncutt-2011-tonic]. The last chord dominates. In one model sensory memory halves in about 1 s (Huron & Parncutt 1993; Temperley proposed 4 s). In subdominant–dominant–tonic progressions most of the variance comes from the final chord (Parncutt & Bregman 2000) [parncutt-2011-tonic].
- **Corpus picture.** Real-music note distributions cluster near the tonic triad, slightly toward the dominant, across very different counting methods and composers from Bach to Scriabin [yust]. Only a few "shapes" in the distribution carry the key; the rest is near-noise (less than 1% for three of six Fourier components) [yust].
- **Disagreement:** frequency is not the whole story. In Aarden's melody corpus the 5th degree is the most frequent note in major, and 1 and 5 are about equal in minor, yet 1 is always the most stable. Rank by frequency: major 5, 3, 1, 2, 4, 6, 7; natural minor 5≈1, 3, 4≈2, 7, 6. Parncutt explains the gap by the root-making power of the fifth (see above) [parncutt-2011-tonic].
- **Circularity caveat:** frequency-based models explain the profile from the cadences used in the experiment. They cannot say where those cadences came from, nor how a mere scale or a short melodic fragment can evoke the full profile [parncutt-2011-tonic].

### The tonic as a triad (Parncutt's own account)

- **Claim.** In major/minor music the main reference is the tonic **triad** as heard, not the single tonic note [parncutt-2011-tonic].
- **Evidence:**
  - The computed "how strongly is each pitch heard inside the tonic chord" profile (from the root-support weights above) correlates about .95 with the Krumhansl–Kessler profiles: .94 major and .95 minor in Table 1 [parncutt-2011-tonic].
  - A fuller version that models every chord in the experiments, with masking and missing fundamentals ("Parn89"), reaches .98–.99 for major and .94 for minor. The text says .98 for major and Table 1 shows .99, a small inconsistency in the source [parncutt-2011-tonic].
  - It is the only model family that **predicts the minor-key 3rd-above-5th surprise**. A model that gets a non-obvious detail right is stronger evidence than one that only fits smoothly [parncutt-2011-tonic].
  - Krumhansl & Kessler themselves noticed that the profile of an isolated triad correlates with the profile of a cadence ending on that triad [parncutt-2011-tonic].
  - Music theorists have long said the same: Rameau; Riemann (the Tonika as a family of tonic-like chords); Schenker (a tonal piece is the "composing-out" of its tonic triad); Zarlino (1573) named the final, fifth and third of a mode as the main cadence points; Lippius (1610/1612) defined major and minor modes by their tonic triads [parncutt-2011-tonic].
- **The causal chain he proposes.** How strongly each pitch is heard in the tonic triad → which notes fit after it, learned by experience → how often composers use each note → felt stability. Stability can also be influenced directly by short-term memory, so the three profiles (salience, prevalence, stability) reinforce each other [parncutt-2011-tonic].
- **Where it fails** (stated by Parncutt) [parncutt-2011-tonic]:
  - In C major the triad model predicts E♭ ≈ D, E ≈ G, and B less stable than B♭. All three are wrong.
  - In C minor it predicts F above D, also wrong.
  - He blames (a) familiarity with the dominant chord, which lifts G and D, and (b) voice-leading effects. For example, a probe B after C–E–G is heard as C moving down to B, implying the familiar chord E–G–B.
- **The leading tone may be a separate mechanism.** Its pull involves the tonic *note*, not the triad. Historically it may predate the triad-based hierarchy: leading tone 13th–14th century, triad hierarchy 15th–16th [parncutt-2011-tonic].
- **What he is not claiming** [parncutt-2011-tonic]:
  - that listeners imagine the tonic chord while rating a probe;
  - that people compute running note counts in real time. The real-time basis is familiarity with typical progressions and voice-leading patterns.
- **Caveats** [parncutt-2011-tonic]:
  - Correlation is not causation. Several rival models reach similar correlations, and many differences between correlations are not statistically significant over 12 data points. He chooses the triad model partly on qualitative grounds.
  - The historical mechanism (composers adjusting note frequencies until they matched the triad's profile) is offered as speculation. Its test (large statistical analyses of historical scores) "is beyond the present scope".
  - He assumes his pitch-matching data and Krumhansl's fit ratings would correlate highly, but says this "has not been directly tested".
  - Non-musicians often could not do his chord-salience task at all.

### Cultural learning and history

- **Fétis (1840s): tonality is entirely cultural.** "Nature provides nothing but a multitude of tones…"; the order of scales comes from "our conformation and education" [wiki-tonality]. He thought that once people internalise modern tonality they cannot hear Renaissance music as its original listeners did, unless they become "musically bilingual" [parncutt-2011-tonic].
- **Riemann, following Hauptmann: tonality is natural.** Only the major third and perfect fifth are "directly intelligible", and the tonic, subdominant and dominant chords (I, IV, V) are related by fifths [wiki-tonality].
- Wikipedia names this as the field's long-running disagreement: is tonality acoustic, neural, a psychological construct, inborn or learned, and to what degree each [wiki-tonality].
- **Parncutt's middle position** [parncutt-2011-tonic]:
  - all perception depends on learning;
  - even "psychoacoustics" includes learned parts, because we learn the harmonic series from voices and environmental sounds, so pitch perception may differ between, say, Western and Indonesian musicians;
  - the major/minor system is culture-specific and cannot be called superior to other systems.
- **Historical timeline** [parncutt-2011-tonic]:

| period | what happened |
|---|---|
| 9th century | parallel fourths and fifths, no thirds |
| late 13th century | thirds and sixths accepted as "imperfect consonances" |
| c. 1200 | first deliberate root-position major triads (Pérotin) |
| 14th century | "double leading-tone" cadences; almost half of the 108 pieces in the Bamberg Manuscript end with one |
| 15th century | fauxbourdon chains of triads; major triads start to serve as final chords (c. 1450) |
| c. 1500 | the "Picardy third": a minor piece ends on a major chord |
| 16th century | most sonorities are triads; the final triad replaces the bare final fifth |
| early 17th century | theory of root and inversion (Harnisch 1608, Lippius 1612) |
| mid-17th century | final-triad endings become the norm, i.e. major/minor tonality is established |

- In this history practice came first and theory followed, and the 24 keys were listed by theorists before Bach used them all [parncutt-2011-tonic].
- Choron (1810) dated modern tonality to Monteverdi around 1595 [wiki-tonality].

## How a listener finds the key from a few notes

- **The note-count route (computers).** Count how often each of the 12 pitch classes occurs (a "chromagram"), then pick the one of 24 key templates (Krumhansl–Kessler-type profiles) that matches best [wiki-tonality] [yust]. This works "well for most pieces" of classical music, though it is a "radical (over)simplification" [wiki-tonality].
  - Yust's analysis: the match is decided mainly by the strength of the fifths/diatonic pattern, which picks the scale, plus the third-related patterns, which pick major vs minor [yust].
  - Correlation matching is slightly biased toward major keys; Euclidean distance does better on minor pieces [yust].
  - Even this route fails on some real examples: both methods picked G major for an E-minor Bach chorale [yust].
- **What a few notes give a human:**
  - Stability profiles can be evoked by an "impoverished stimulus" such as a short melodic fragment or a scale (Krumhansl & Shepard 1979). Pure counting models struggle to explain that [parncutt-2011-tonic].
  - Order matters, not just the set of notes. Reordering the notes of an arpeggiated C major triad can make listeners hear F major more strongly than C major (Brown, Butler & Jones) [yust]. Key finding and melodic continuation depend on each other (Larson 1997) [parncutt-2011-tonic].
  - The last sounds weigh most (the recency effect, see the short-term memory part above) [parncutt-2011-tonic].
  - Outer voices, especially the bass, are more likely to be heard as root or tonic because other tones mask them less. Ending with the tonic in both the top voice and the bass strengthens closure [parncutt-2011-tonic].
- **What establishes a key for sure:**
  - A single held or repeated triad is *not* automatically heard as the tonic.
  - In major/minor music a chord normally has to move to its dominant and back, ideally through a "predominant" (subdominant-type) chord first (I–IV–V–I or I–ii–V–I), before a key is really established (Caplin) [parncutt-2011-tonic].
  - Réti: in I–x–V–I, the V–I step alone "produces the effect of tonality" [wiki-tonality] [wiki-dominant-music].
  - Dahlhaus lists the standard formulas: I–ii–V–I, I–IV–V–I, I–IV–I–V–I, and the circle-of-fifths chain [wiki-tonality].
- **Two kinds of tonality (Réti)** [wiki-tonality]:
  - **melodic tonality** (chant, much non-Western music): every note relates to a basic note, and the melody could break off and return to it almost anywhere;
  - **harmonic tonality** (e.g. Mozart): the melody follows a strict harmonic-rhythmic plan, with points from which returning to the tonic would be "illogical".

## The dominant and the leading tone: why home pulls

- **Dominant** = 5th scale degree (G in C). It is called dominant because it is second in importance to the tonic; its chord has "dominant function", an instability that needs the tonic to resolve [wiki-dominant-music].
  - Tonic and dominant are the most common chords in tonal music; "there are two harmonic directions: toward I and toward V" [wiki-dominant-music].
  - The strongest cadence, the **authentic cadence**, is V→I. A phrase that stops on V is a **half cadence** (it sounds unfinished) [wiki-dominant-music].
  - The rule to go to the dominant key and come back was so standard in the 18th century that a listener "would have been puzzled" without it (Rosen) [wiki-dominant-music]. Modulating to the dominant raises tension; modulating to the subdominant relaxes [wiki-dominant-music].
- **Dominant seventh (G7 = G–B–D–F in C).** It contains the dissonant tritone B–F. B rises to C and F falls to E, landing on the C major chord. This is part of why V7–I is the strongest cadence [wiki-consonance-and-dissonance] [wiki-tonality]. Pop listeners expect this tritone to resolve, to C or, in a deceptive cadence, to A minor [wiki-tonality].
- **Leading tone** = 7th degree when it lies a **semitone** below the tonic (B in C); it "has a strong affinity for and leads melodically to the tonic" [wiki-leading-tone].
  - Forte's demonstration: play a G major scale and stop on F♯; you feel a lack. He argues the strongest melodic and harmonic progressions in general move by half step [wiki-leading-tone].
  - In the classical definition the leading tone rises by semitone into the tonic in the final V–I [wiki-tonality].
  - The diminished chord on the leading tone (B–D–F) behaves like a dominant seventh without its root [wiki-leading-tone]. Pitch-perception experiments confirm that listeners hear a "missing root" G under B–D–F [parncutt-2011-tonic].
- **Paradox in the numbers.** The leading tone rates *low* on the stability profile (2.88 of 7 in major) [parncutt-2011-tonic]. Parncutt's explanation: it is unstable harmonically (weakly heard inside the tonic chord) *and* melodically (it tends to move), so it resolves to its "nearest salient neighbour, the tonic" [parncutt-2011-tonic]. Temperley raised the leading tone's value in his key profiles by hand, to reflect its key-defining role [parncutt-2011-tonic].
- **Chord-to-chord pull** [parncutt-2011-tonic]. A major or minor triad faintly suggests missing roots a fourth and a sixth above its own root. When roots fall by fifths or thirds (IV–ii–V–I), each chord's faint "ghost" pitches become real notes in the next chord. This gives a sense of forward motion toward the cadence; progressions in the other direction sound static.
- **Expectation and emotion** [parncutt-2011-tonic].
  - The final tonic chord is a "realised implication". Withholding it, as in an interrupted cadence, surprises or frustrates, and can make the next cadence's tonic more strongly expected (Meyer's theory: emotion arises when an expectation is held up).
  - Implication runs both ways: the opening tonic triad also implies what follows.
- **Other "tendency tones"** (semitone pulls) [wiki-leading-tone]:
  - ascending to the tonic: major 7th → octave;
  - descending to the tonic: ♭2 → 1;
  - into the dominant: ♯4 → 5 and ♭6 → 5;
  - counts per mode: Lydian has two ascending tendency tones, Ionian (major) one, Mixolydian none; Phrygian has two descending ones, Aeolian (natural minor) one, Dorian none. The source links these counts to the modes' "brightness" and "darkness".
- **Disagreement:** Kurth held that the major and minor thirds carry "latent" tendencies (toward the fourth and the whole tone) that establish tonality. Dahlhaus answers that the pull comes from harmonic function and context, not from the interval itself [wiki-leading-tone].

## Major vs minor, and why minor needs the raised 7th

- Major scale: tone–tone–semitone–tone–tone–tone–semitone. Natural minor: tone–semitone–tone–tone–semitone–tone–tone, so its 3rd, 6th and 7th degrees are a semitone lower [wiki-key-music]. Parallel keys share a tonic (C major / C minor); relative keys share notes (C major / A minor) [wiki-tonic-music] [wiki-key-music].
- **The problem.** In natural minor the 7th degree lies a whole tone below the tonic (G below A), so there is no leading tone. The dominant chord comes out *minor* (E–G–B in A minor) and "the absence of the leading tone made composing a satisfactory cadence difficult" [wiki-minor-scale].
- **The fixes:**
  - **Harmonic minor** raises the 7th (G♯), restoring the leading tone and a major dominant chord (E–G♯–B). It leaves an awkward augmented second between degrees 6 and 7 (3 semitones) [wiki-minor-scale] [omt2-1-13-minor-scales-scale-degrees-and-key-signatures].
  - **Melodic minor** raises both 6 and 7 going up, and lowers them coming down [wiki-minor-scale].
- The standard definition requires this fix: dominant function needs a major triad a fifth above the tonic that contains the leading tone, so "to achieve this in minor keys, the seventh scale degree must be raised" [wiki-tonality] [wiki-dominant-music].
- Historically the same thing was done by the medieval *musica ficta* rules: leading tones added at Dorian and Mixolydian cadences, B flattened to avoid tritones, the third raised at final cadences. This is the usual story of how the modes turned into major and minor [parncutt-2011-tonic]. In modes without a leading tone, a raised 7th is often used at cadences [wiki-leading-tone].
- **Psychoacoustic difference** [parncutt-2011-tonic]:
  - the major triad has the clearer root, which is why stability and frequency differ more in major;
  - in the minor triad the third is almost as strongly heard as the root, hence 3 above 5 in the minor profile. The 14th century's fondness for the first-inversion minor triad is consistent with this.
- **Emotion:** Lippius (1612) already called the major-triad modes "natural … vigorous and cheerful" and the minor-triad modes "soft … weak, sad, and serious". Parncutt calls this a starting point of modern research on major/minor emotion [parncutt-2011-tonic]. The saved sources contain no experimental data on this.

## Universal vs culturally learned: what the evidence says

**Points toward universal (sound and ear):**

- The harmonic series exists in every voiced sound, and hearing a fundamental from a harmonic pattern is a general feature of hearing [wiki-harmonic-series-music] [parncutt-2011-tonic].
- Missing fundamentals are heard by both musicians and non-musicians. Schneider et al. 2005 found no difference; Seither-Preisler et al. 2007 found musicians hear them more clearly [parncutt-2011-tonic].
- Roughness has a physiological basis in the ear's critical bands [wiki-consonance-and-dissonance].
- Major/minor triads are the only three-note chords that maximise fusion and avoid rough intervals [parncutt-2011-tonic].
- In medieval chant (no harmony), final notes follow a ranking predicted from the harmonic series [parncutt-2011-tonic]:
  - Ambrosian chant finals: G 41%, D 22%, F 9%, B 1%;
  - Parncutt & Prem's sample of 475+ chants: finals rank G, D, E, F, C, A, B.
  - **Weak:** the sample is preliminary and other explanations exist (a pentatonic origin, or the semitone avoided for cultural or religious reasons).
- Pankovski & Pankovska: "consonance and dissonance are biologically dependent for the more consonant sounds, and culturally dependent for the more dissonant sounds". A software neural network reproduces Helmholtz's consonance ranking by learning sound statistics [wiki-consonance-and-dissonance]. **Weak:** one paper, reported only on Wikipedia, and the model is itself a learning model.
- A 1996 paper by Schellenberg & Trehub, "Natural Musical Intervals: Evidence from Infant Listeners", appears in the tonality article's reading list, but the saved sources give none of its results. Do not cite findings from it without fetching it.

**Points toward learned (culture and exposure):**

- Krumhansl & Kessler concluded that the profiles come mainly from exposure, not physiology. Untrained listeners produce them too, which points to passive learning [parncutt-2011-tonic].
- Listeners pick up new note statistics, such as Finnish hymns or artificial sequences with controlled frequencies [parncutt-2011-tonic].
- More experience makes profiles less noisy. Non-musicians often failed Parncutt's chord-salience task [parncutt-2011-tonic].
- Consonance itself has shifted over history:
  - medieval theory treated thirds as imperfect, and the fourth above the bass became a dissonance in the Renaissance;
  - the minor 7th and major 9th have been legitimised in Romantic music and jazz;
  - jazz theory (George Russell) treats the tritone over the tonic as fairly consonant [wiki-consonance-and-dissonance].
- Other systems organise "home" differently:
  - in Arabic maqam the "dominant" can be a fourth (Bayati) or a minor third (Saba) above the tonic, and a maqam can have more than one dominant [wiki-dominant-music];
  - gamelan uses inharmonic gongs and prizes beating [wiki-consonance-and-dissonance] [parncutt-2011-tonic];
  - rock largely lacks a diatonic leading tone, so its harmony is "distinct" from classical tonality even where it is tonal (Moore) [wiki-tonality];
  - blues and Celtic song follow "subterranean" traditions organised differently, often modally [wiki-tonality].
- The major/minor system took roughly 400 years of European practice to settle (see the timeline under *Cultural learning and history*) [parncutt-2011-tonic].
- Parncutt names social, cultural and political reasons for the system's global spread: association with elites, the myth of classical perfection, Western dominance. He gives one cognitive reason, that its clear structure is easy to remember. He refuses to call it more "natural" or superior [parncutt-2011-tonic].

**Net reading.** No source claims the tonic is purely innate. The best-supported position in these sources:

- the ear supplies biases: a fifth points to its lower note, and some chords are smooth and fused;
- one musical culture amplified those biases over centuries into a statistical regularity;
- each listener learns that regularity by exposure [parncutt-2011-tonic].

This is an interpretive synthesis, not a settled result. Its historical half rests largely on argument plus sketches (Parncutt's prevalence-over-time Figure 3 is explicitly "no more than a sketch"), not on corpus measurements [parncutt-2011-tonic].

## Disagreements and weak spots, in one place

- **Is the tonic a note or a chord?** Krumhansl and most music psychologists treat it as a note; Parncutt (following Rameau, Riemann and Schenker) as a triad. He suggests the leading-tone pull may still be note-based [parncutt-2011-tonic].
- **Natural vs cultural.** Helmholtz and Riemann vs Fétis; Parncutt in between [wiki-tonality] [parncutt-2011-tonic].
- **Smith (consonance-first) vs Parncutt (salience-first).** Both fit the data (.89–.95); Parncutt prefers his on historical and scope grounds and admits both may be right [parncutt-2011-tonic].
- **The minor 3-above-5 result** may depend on the type of tone used in the experiment [parncutt-2011-tonic].
- **The Krumhansl–Terhardt feud.** Two research schools largely ignored each other, though their methods are near-equivalent [parncutt-2011-tonic].
- **Fit statistics.** Correlations over only 12 values are fragile: .99 vs .94 is only just significant [parncutt-2011-tonic].
- **Untested assertions** in Parncutt are flagged under his account above: the equivalence of the two methods, and the historical corpus test.
- **wiki-key-music says a chord's root is its lowest pitch.** That is a simplification; roots can be implied and chords inverted [parncutt-2011-tonic] [wiki-tonic-music].
- **Plomp–Levelt specifics and infant/cross-cultural experiments are not in the saved texts.** Fetch them before the summary relies on them.

## Plain-language takeaways for the summary

- A melody "knows where it is going" when it heads for the tonic or tonic chord. It is surest when it gets there through dominant → tonic, with the leading tone stepping up a semitone into the home note [wiki-dominant-music] [wiki-leading-tone] [parncutt-2011-tonic].
- Ending a phrase on 5 or on V sounds like a comma (half cadence); ending on 1 over I sounds like a full stop [wiki-dominant-music] [parncutt-2011-tonic].
- Home-ness grows with how often and how long the tonic and its chord notes sound, especially at phrase ends and in the bass and top voice [parncutt-2011-tonic].
- In minor, a cadence needs the raised 7th to really close [wiki-minor-scale] [wiki-tonality].
