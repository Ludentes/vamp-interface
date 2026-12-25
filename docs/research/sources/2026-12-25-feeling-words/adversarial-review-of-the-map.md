# Adversarial review: words-to-music map (2026-12-25)

Reviewed: `docs/research/2026-12-25-words-to-music-map.md`. Critique only, nothing in it was changed.
Probes in this folder: `probe_tables.py` (tables of PMC7396614), `probe_power.py` (test thresholds).

## Verdict

**Not ready to build on as a dictionary.** The Eerola numbers are copied correctly. The step from them to our words is the weak part:
no saved study asked listeners about "darker", "brighter" as a wish, or "menacing", yet those cells carry mark A.
The Menacing table is the worst cell block (wrong emotion's column, a missing major means, a contrast the source does not state).
Two claims about our own system are wrong in a way that would misdirect work (E4, the breath trial).
Good enough now: the idea of three meanings of "darker", and the lesson's score-only buttons, presented as our proposal.

## Findings by severity

### Blocking

**B1. The A marks answer a different question.** Eerola's listeners rated happy, sad, scary, peaceful; Hong's rated "What is the mood of the music?" from very negative to very positive.
"Sad", "scary" and "negative" were silently renamed "darker". The only saved source where people used "dark" as a word for sound is SocialEQ, and there it is about equaliser curves ("deep: throbbing, dark").
So: minor makes music *sadder* = A; minor is what a person means by *darker* = D. Same for brighter and menacing.
- Change: "| Darker **harmony** | major → minor (A);" and "| Darker **height** | move the tune or the band down (A) |"
- To: "major → minor (A for sadder, D for the word 'darker')"; "move the whole piece down (A for scarier and more negative, D for 'darker')".
- Add to the marks: "The mark is for the feeling the study asked about. That our word means this feeling is always D until we test it."

**B2. Menacing, "Minor with sharp clashes: half step, tritone, major 7th | B": MISATTRIBUTED.** Table 3 of PMC7396614 gives these to **anger**: "Minor, chromatic, strong dissonance (up to atonal), large intervals, esp. major seventh, augmented fourth".
Its **fear** cell says only "Minor, strong dissonance, diverse intervals". A half step is in neither; the nearest is "prevalence of small intervals", under **sadness**.
- To: "Minor with strong clashes (B, fear). Tritone and major 7th are listed for anger, not fear (B); the half step is ours (D)."
- Also say that the same fear column **disagrees** with our menace: fast, ascending, many short tones, staccato, "bright register", soft with abrupt changes. The document uses the column and does not tell the reader.

**B3. Menacing omits loudness, and hides that the A source points away from slow.** Eerola, scary: louder, β 0.20, sr² 0.08, as much as mode. It is in the document's own table and missing from the Menacing table.
Speed for scary is **faster** (β 0.07, p < .01, sr² 0.01), articulation is not significant, timbre brighter (0.15). So "slow" rests only on the anxiety description.
- Add a row: "Louder, or quiet with sudden loud entries | A for scary (louder); description for sudden entries".
- Add: "Slow is from the anxiety excerpts only; in Eerola speed hardly mattered for scary, slightly faster."

**B4. "Scary" in the main table is really angry + scary.** Source: "The emotions were tender/peaceful, happy, sad, angry/scary in Stockholm and tender, peaceful, happy, sad, and **angry** in Jyväskylä"; the answers were pooled.
26 of 46 listeners never saw the word "scary". The authors call the varying labels "a design weakness". For "menacing" this matters more than any number in the table. "Peaceful" is likewise pooled with tender.
- Change "asked how happy, sad, scary and peaceful each sounds" to "asked how happy, sad, angry-or-scary and peaceful-or-tender each sounds (one of the two labs asked only 'angry')"; rename the column "Scary / angry".

**B5. "no sung note below E4" is in the wrong column and too wide.** It is a limit of **ACE's Russian voice**, not of CHiAKi. `2026-12-21-ace-ru-cover-noised-start.md`: "On the same E4 guide, ACE's English voice sings A3–C4 at pitch; its Russian voice lifts every note below about E4". At K=2 low notes were hit 0.63-0.86.
As written it forbids lowering the voice in the playground, where CHiAKi sings without ACE, and in English.
- CHiAKi cell to: "ready; its own low limit not measured". ACE cell to: "follows the guide; in Russian no sung note below E4 (production rule), English sang A3-C4 at pitch".

### Serious

**S1. "Major or minor decides happy and sad, but hardly scary" / "switching to minor alone should be weak": OVERREACH.** Figure 2: scary rises from about 1.9 (major) to 2.7 (minor), read by eye. The whole six-step fall in height gives about 1.25, 20 dB of loudness about 0.95. One switch gives about two thirds of the full height range.
sr² ranks variance inside this design; it is not the size of a change a listener hears.
- To: "Minor also makes it scarier, by less than it makes it sad; about as much of the differences as loudness (8 %). Rewriting the piece and lowering it do more."

**S2. The terror/dread evidence is a two-page conference abstract.** The saved PDF has no table, effect size or test. Mark A is defined as "an experiment changed this one thing... we read the paper"; neither half holds. The clips differ in everything at once.
- "A as description of 50 dread excerpts" → a new mark, e.g. "E: experts described real excerpts; nothing was varied; abstract only". Same for "Panic, terror" and "A for the measurement" in Brighter.
- Authors' word is **anxiety**, not dread. "even", "heavy" and "**low** figure" are not in the source: it says "ponderous marching tempi, held tones, sudden entrances, dynamic swells, and figurations that evoke whispering, footsteps, or ticking clocks".

**S3. "Not: faster, higher, shrill... A for the contrast": OVERREACH.** The source says terror is "frantic, noisy, **thundering**, and shrill". "Faster" and "higher" are not stated, and thundering points low.
- To: "Not frantic, noisy, shrill (described for terror). Faster and higher: our reading (D)."

**S4. Scale-step order is unusable and marked too high.** From major, the order is 7th, **3rd**, 6th, 2nd (Mixolydian, Dorian, Aeolian, Phrygian). The text drops the 3rd, so "lower the 7th, then 6th" gives major with b7 b6.
Mark A contradicts "known to us from papers citing", which is D by the document's own table. Hong's citation supports only groups: Ionian > Lydian and Mixolydian > Dorian and Aeolian; Phrygian lowest comes from Parncutt's text, "at least when the tonic is held constant", with familiarity as a second cause.
- To: "from major lower the 7th, 3rd, 6th, then 2nd step, same home note (D: read only in papers citing Temperley and Tan)".
- "Lydian... is rated less happy" has no mark: add D, same reason.

**S5. "Slower beat" and "less busy" were not separated by the source.** Eerola changed **tempo** and named the level by notes per second over all voices. Nobody kept the beat and removed notes. So "Less busy", "Happier: busier" and "not only the beat" have no A.
- "Slower pushes towards sad and peaceful (A)" → "A slower tempo pushes... (A). Fewer notes at the same beat: probably the same way (D)". "Happier: ... faster (A), busier (D)".

**S6. Hong is told without its main limit: GENEROUS.** "height made a bigger difference than mode" holds for C1-C7 (0.45 vs 0.14). For C3-C7 it is 0.103, below mode, and the authors then say the ranking is "consistent with that found by Eerola". Song melodies live in C3-C7. So "the two studies differ on which is first" is false for our range.
"minor between C3 and C7 often positive" is also generous: the source says "relatively neutral for C3-C7" for chords, slightly positive for scales.
- To: "Over the whole piano height mattered more, because of the very low octaves; between C3 and C7, where songs live, mode mattered at least as much, as in Eerola."

**S7. The breath trial: wrong count, overstated result.** "tried once in English... worse, trembled". Our records: tension -20, breathiness +25 was tried in **Russian too** (`2026-12-21-guide-singers-ru.md`, chiB; blues in `2026-12-23-chiaki-guide-retest.md`), in English across 8 seeds with words better in 6 of 8 (p .03).
The verdict was one listen, one seed: "B is decent", "a **very slight** tremble"; Awata trembled too; `tremble.py` did not confirm it; the document itself lists this as provisional.
- To: "breath +25 with tension -20 together: words as good or better, one blind listen in English found it slightly worse with a very slight tremble, not confirmed by measurement; Russian not compared by ear. Never moved separately."

**S8. "Darker" meanings are not "separate controls".** Moving down also darkens the spectrum; Eerola's loudness changed timbre too ("not just a simple scaling"); the timbre levels changed only the **melody** instrument and differed in more than brightness.
- To: "Three things we can ask for separately; they leak into each other: lower also sounds duller, softer also sounds duller."
- "move the tune **or** the band": the study moved the whole piece. "Take the band down, not the voice" is our untested idea (D).

**S9. SocialEQ: GENEROUS.** "Warmer: people agree only partly" vs "Tinny, deep: fairly high agreement". Scores: tinny .294, deep .164 (6 sessions), warm .130 (rank 10 of 324 words, 57 sessions, inflated because it was the example word). Deep and warm are close. "fairly high agreement" in the paper is said of *sharp*.
Neither row gives any **means**, though the column promises it. B is also wrong: this is a primary study.
- To: "Tinny: clearest agreement; deep and warm: weaker, close to each other. Equaliser settings only." Give the direction (from the curves) or move both rows out of the table.

### Moderate

- **M1. "Nearly all listeners were Western": not supported.** AffectMachine was tested at NUS Singapore; Hong's authors are in Hong Kong and give no nationality. Eerola says "various ethnicities". To: "Many listeners were musically trained Europeans or Asian students; none Russian that we know of."
- **M2. "Livingstone... 78 %": UNVERIFIABLE** in the saved sources (the saved page is a robot check). Mark D and say "from a search summary". Same for "20 performers" and "ninety years" (Eerola does say "since the 1930s", which supports ninety years).
- **M3. "steps work roughly in a straight line":** faithful overall, but the exceptions are exactly scary (+3 %) and peaceful (+8 %), for timbre, height and loudness. Say so: calm and menace sliders need checking in the middle. Height for scary flattens at both ends (Figure 2).
- **M4. "Additive... can be partly replaced by another":** the paper calls literature "inconsistent"; mode with tempo and mode with height were significant before correction. Soften to "no interaction survived correction".
- **M5. "Using the piece written to be scary":** the paper calls it only "Music struct. 3" and never names the reference category. Identification rests on β 1.56 and Figure 2. Very likely right, but it is inference; say so. The other two structure rows (happy 3 %, sad 2 %) are left out silently, and 33 % is one contrast, not the whole effect of the piece.
- **M6. Blank directions:** sad/height is lower, sad/loudness softer, scary/speed faster. The last matters (B3).
- **M7. ACE column says "words unreliable, not measured".** Pick one. Measured by us: caption does not give swing (0.98-1.07); it does change genre sound partly (genre scan, 25-27 of 48); a dry caption reduces ringing; caption tokens get 1-2 % of attention in word-reading layers. Put these in the sound and speed cells.
- **M8. "Inner direction... none known / not for this":** `2026-12-25-demon-analysis.md` records TADA: on the older ACE-Step layers 7-8 carried **mood, tempo**, genre, and steering beat prompting (32 listeners). To: "found on the older ACE-Step (TADA), not on 1.5".
- **M9. "its own dialect is four controls":** the pitch model also takes expression (`use_expr: true`, we run it at 60), and we add vibrato. For menace or calm these are more musical than voice size.
- **M10. Missing road:** ACE's timbre reference (another recording as colour) is in our cover node and in the DEMON notes. It is the obvious candidate for "darker sound" and is absent from the table.
- **M11. "Loudness: missing in the score"** is right for the spec (audit item 19), but the renderer has fixed velocities and drum accents, and the final mix can change level. "partly: fixed in the renderer, not in the score" is more exact.

## What three professionals would attack first

**Composer.** "Darker harmony" is taught as a swap to minor. In practice it is more often voicing and bass: close low thirds, chord inversions, a pedal note, minor iv, bVI, bII, less root motion. Swapping mode under an unchanged tune breaks the tune: the melody's 3rd, 6th and 7th must move too, and in minor the V chord must be chosen.
Eerola's minor was plain Aeolian with a **minor** dominant (Vm-Im). Our score uses the raised leading tone. The 54 % is not for our minor.
Say whether the tonic stays: parallel minor (C to Cm) and relative minor (C to Am) are different buttons.

**Film composer.** Menace is mostly silence, texture, a drone, slow swell, register gap (very low plus thin high), and *not* showing the threat. The map has no row for silence, sparseness, drone, or a repeated obsessive figure that grows. "Slow, heavy, even march" is one cliche; a quiet fast ostinato is just as menacing.
Clashes in the band also need checking against our rules: the accompaniment code avoids semitone and major-seventh rubs with the tune, so "sharp clashes" are not simply **ready**.

**Music psychologist.** Expressed or felt? Eerola asked for expressed feeling. The map never says which it wants; "scary" expressed may be enjoyable. Also: mark by word tested (B1), pooled labels (B4), sr² read as effect size (S1).

**Genre dependence, absent from the map.** Minor is neutral in funk, blues, disco, tango and much Russian song; blues puts b3 and b7 over major chords without darkness; Lydian is film wonder, Phrygian can be metal or flamenco; bright distorted guitar is menacing in rock. All cells need "in tonal, pop-like music".

**Missing meanings.**
- Darker: the lyrics; fewer layers, less reverb brightness, thicker low chords; "more serious". For a song with words, text may beat every other means.
- Brighter: clearer or less muffled mix, higher voicing with the same tune, more open chords, more lively.
- Slower: half-time feel (same tempo, drums at half speed), slower chord changes, laid-back placement behind the beat, slower build. Half-time is the best answer to "slower" that keeps the words short, and it is missing.
- Menacing: angry threat (loud, near) and hidden threat (quiet, far) are two meanings; the map silently picks the second.

**Missing words** a visitor or client will say before "tinny": sadder-but-hopeful, funnier or playful, solemn, mysterious, dreamy, nostalgic, more dramatic, simpler, more modern, more alive. Playful, solemn and mysterious matter for a museum.

**Question at the end.** "Darker: sadder chords, lower, or a duller sound?" explains the word by "sadder", the very mix-up the map wants to avoid. Say "different chords". "Change chords first" when live is the riskiest change: it can clash with the singing tune. Lower band or darker instrument is safer (D either way).

## Would the proposed tests decide anything?

**As written, no.**
- "clearly more often than chance" has no number of listeners, seeds, songs or a threshold.
- Six words at 5 % each: 26 % chance that at least one passes by luck (`probe_power.py`).
- One song, one starting mode. "Darker" from a minor song has nowhere to go; a floor effect looks like failure.
- No amount, so a null may mean "too small". No positive control (a take surely darker, e.g. low-pass) to show that listeners and metric work.
- "Which is darker?" is answered "the changed one" if anything changed. Needs a pair changed in another way, and questions on neighbours (sadder, lower, quieter).
- Our own rule is not in it: one version hidden twice, a second set must agree, matched loudness (recipe, *Listening tests*).
- "Share of right notes" is a survival gate, not a measure of the word; busyness and loudness shift with seed. One primary measure per word, named beforehand.
- "Same words made in the score" compared with ACE takes confuses road with sound quality. Compare each road with its own unchanged version.
- CHiAKi: no pass rule at all.
- Playground as a test: the lesson teaches our answer first, then the game asks for it. Answers from people who saw the lesson cannot count. Visitors also choose themselves and repeat.

**Smallest version that would decide.** One word: "darker" (Russian listeners: «темнее» and «мрачнее» half each).

1. *Machine only, ACE by description.* Four descriptions: usual, usual + neutral word, usual + dark, usual + bright. Two songs (one major, one minor), 16 matched seeds = 128 takes. By our timing (40.6 s for eight) about 11 minutes of GPU.
   One measure fixed beforehand: spectral centroid of the band, loudness matched. Pass: dark is below **neutral** in at least 13 of 16 seeds in **both** songs (p = .011 each), bright above it, words and notes gates hold. Fail: this road is closed for "dark sound"; no listeners spent. It says nothing about minor or mood.
2. *Listeners, score only.* Four short tunes; each with three changes (parallel minor; whole band lower; duller sound at equal loudness), one same-versus-same pair, and one irrelevant change (e.g. shorter notes). 20 pairs, about 8 minutes. "Which is darker, first, second, no difference", order random.
   A listener counts for a change if they pick it in at least 3 of 4 tunes (31 % by guessing). With 20 listeners a change passes at **12** (p = .007, under .05/3); if people really pick it 70 % of the time the chance to see it is 77 %, at 80 % it is 99 %. The irrelevant change must not pass.
   Then one free question per change: "what else changed?" in their words. That is the real dictionary.
3. Repeat with new tunes before any cell gets "tested by us". Only then the next word.

Fewer than about 12 listeners cannot separate "works" from "not enough people". Kirill's ear alone can pick a sound, not define a word.

## Where the text sounds surer than its marks

- "'Darker' has at least three meanings" - none of the saved studies shows it; it is our analysis. Useful, D.
- "So a control with an amount makes sense" - true for four short piano-accompanied clips; not shown for songs with voice.
- "**notes carry harmony, height and speed. The generator carries the sound.**" - contradicted by our own finding that covers carry the guide's sound (`2026-12-24-rewrite-lost-words.md`: "covers carry the guide singer's sound") and that the guide thins the band (genre scan). A darker instrument in the guide may matter more than a word.
- "**ready**" for clashes - see the film composer above.
- "Kirill rejected long vowels" is used correctly, but "write more syllables" undoes the slowing: more syllables is busier.
- "Their steps, useful as slider ends" - the top speed 6 notes a second counts all voices, not sung syllables; F3 to B5 is not a sung range. Not ends for our sliders.
- "The first two score-only buttons can be made without any ACE result" - true, but calling the buttons "darker" teaches an untested claim. Let the lesson ask rather than tell.
- Frontmatter has no last-checked date; fine under the project's schema.

## Checked and found solid

- **Every filled cell of the Eerola table**: 7 rows by 4 columns, sr² and given directions match Table 1 (paper p. 6). FAITHFUL.
- 200 versions, four pieces, six cues; speed, height, loudness, note-length and instrument levels. FAITHFUL (note lengths are "roughly").
- "For scary the piece itself counts most, then low height": sr² 0.33, then 0.15. FAITHFUL (see M5 on naming the piece).
- FEARMUS: 100 excerpts, 50 + 50, terror brighter by four measures. FAITHFUL to the abstract.
- Sad tune (narrow, descending, steps), tender and angry rows against PMC7396614. FAITHFUL; note that it lists "dark register" for tender and "bright register" for sadness, which the map leaves out.
- "More energy: faster, busier, louder" against AffectMachine (60 to 200 bpm, denser, higher velocity with arousal). FAITHFUL, mark C right; its listener check (26 people, R² .96 for arousal, .90 for valence) deserves a mention.
- Mixed reading of Lydian: less positive than major in Hong's citation. FAITHFUL as a second-hand claim. Parncutt's second-hand summary explains it by familiarity.
- "no loudness input": `use_energy_embed: false`, `predict_energy: false`. Breathiness, tension, key shift ("voice size") and speed inputs are on. Correct.
- Score: modes, borrowed chords, home/away functions exist in `scripts/music_spec/harmony.py`; dynamics and articulation fields do not exist. Correct.
- DEMON directions: brightness, warmth, roughness, density trusted; attack failed. Correct against our analysis; the originals were not re-read here.
- Decision not to use DEMON's code: stated correctly.
- Unread books are honestly listed. The big XML is logged as timed out, but the saved file is complete (it ends with the closing article tag).

## Limits of this review

Figure 2 values are read by eye. DEMON and TADA were checked against our notes, not the originals. Musical judgements above are mine, not sourced. The claim about bright menacing guitars, funk and so on is common knowledge, not cited evidence.
