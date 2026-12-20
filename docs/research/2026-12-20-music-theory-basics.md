---
status: live
topic: music-generation
---

# Music theory basics: how music is written, where it goes, why there is a home note

Kirill asked for basic music theory: how music is written down, how sounds "go somewhere", and why there is a
key note. He rated our first song-spec drafts the same day (blind listening, see
`2026-12-20-song-spec-drafting-comparison.md`, *Blind listening of the winners*). The recurring complaints were
notes that end abruptly, phrases that sound unfinished, "a collection of words rather than proper text", and a
melody that "does not know where it is going". He is not a musician, so this doc also proposes a way to grade
drafts that does not need a musician's ear.

Sources are saved in `sources/2026-12-20-music-theory-basics/` (Open Music Theory 2e chapters, Wikipedia,
Parncutt 2011 on the tonic, Hatten 2012 on Larson's musical forces, two reviews of Huron's *Sweet Anticipation*,
a seminar survey of tension models) and `sources/2026-12-20-song-grading/` (SongEval, SongBench, Audiobox
Aesthetics, TuneJury, a human-preference study, a metrics survey). Three reading notes with a source on every
claim are in the theory archive: `notes-fundamentals.md`, `notes-tonic.md`, `notes-motion.md`. Claims below
carry the source slug; where it says *inference*, it is ours. Theory focuses on Western common-practice music
(classical, hymn, folk, most ballads); pop works mostly the same way at the phrase level, with known
exceptions noted.

## How music is written down

- **Pitch.** Doubling a frequency gives the same note an octave higher (2:1), so pitch repeats every octave.
  Western music divides the octave into 12 equal steps (semitones). C4 is middle C, MIDI 60 [wiki-octave,
  omt2-1-05].
- **Scale.** A key uses 7 of the 12 notes. The major scale is the step pattern whole-whole-half-whole-whole-
  whole-half (in C: C D E F G A B). Minor has three forms; the "harmonic" and "melodic" forms raise the 7th
  note so it can pull up to the home note [omt2-1-12, omt2-1-13].
- **Scale degrees** name each note by its job, numbered from the home note: 1 tonic, 2 supertonic,
  3 mediant, 4 subdominant, 5 dominant, 6 submediant, 7 leading tone [omt2-1-12].
- **Rhythm.** Notes have written lengths (whole, half, quarter, eighth…); dots and ties make them longer, and
  silence is a written rest. A time signature groups beats into bars; in 4/4, beat 1 is strongest and beat 3
  next. Bars themselves group in 2s and 4s ("hypermeter") [omt2-1-08, omt2-1-09, wiki-metre-music].
- **Chords.** A triad stacks two thirds on a note (C-E-G). In a major key the triads on each degree are
  I ii iii IV V vi vii° (in C: C Dm Em F G Am B°) [omt2-1-16, omt2-1-19].
- **A lead sheet** (melody with lyrics under the notes, chord symbols above) is exactly what our song spec is
  [wiki-musical-notation].

## Why there is a home note (the tonic)

- In a key, one note sounds like rest. Pieces usually end on it and every other note is heard relative to it
  [wiki-tonic-music, wiki-key-music].
- **It is measurable.** Listeners hear a key set up and then rate how well each of the 12 notes "fits" (1-7).
  In C major: C 6.35, G 5.19, E 4.38, F 4.09, A 3.66, D 3.48, B 2.88, the five notes outside the scale
  2.2-2.5 (Krumhansl & Kessler 1982) [parncutt-2011-tonic]. So the hierarchy is: the home note, then the
  other notes of the home chord (5, 3), then the rest of the scale, then everything else. Untrained listeners
  give the same shape; musicians just use more of the scale.
- **Why, in short:** no single proven cause. The best-supported account combines three things
  [parncutt-2011-tonic]:
  - the ear: every sung or played note contains overtones, and some notes and chords fuse smoothly (major
    and minor triads are the only three-note chords with a fifth and no clashing seconds);
  - statistics: the home note and its chord are heard most, and longest, especially at phrase ends, and
    listeners absorb those frequencies;
  - learned patterns: listeners know that the dominant chord (V) leads to the home chord (I).
  Parncutt's own claim: the home is really the **chord** (C-E-G), not one note; the fit ratings match how
  strongly each pitch is heard inside that chord (r ≈ .95).
- **The pull home** is strongest from the note a semitone below (the leading tone, B→C in C) and from the
  dominant chord (G or G7), whose tense B-F interval resolves onto C-E [wiki-leading-tone,
  wiki-dominant-music]. In minor, the 7th must be raised to get that pull [wiki-minor-scale].
- **Universal or learned?** The ear supplies biases; one culture amplified them over about 400 years; each
  listener learns the result by exposure. Other traditions (maqam, gamelan, blues) organise "home" differently
  [parncutt-2011-tonic, wiki-tonality]. This is an interpretation, not settled science.

## How sounds go somewhere

Music moves because notes and chords differ in stability, and listeners expect unstable things to move to
stable ones.

- **Three chord jobs.** Tonic (T, I: home), predominant (PD, IV or ii: leaving home, heading for the
  dominant), dominant (D, V or V7: urgent, wants home). A phrase normally runs **T → PD → D → T**, rarely
  backwards [omt2-libretexts-cadences, omt2-4-07].
- **Cadences are punctuation.** A cadence is where melody and harmony end together [omt2-libretexts-cadences]:
  - full stop (perfect authentic): V→I, melody lands on 1, usually from 2 or 7;
  - softer stop (imperfect authentic): V→I with the melody on 3 or 5;
  - comma or question (half cadence): the phrase stops on V; it "calls for continuation";
  - surprise (deceptive): V→vi instead of I; it promises a real ending later;
  - "Amen" (plagal): IV→I.
  The last note of a cadence is usually longer, or followed by a rest, and falls on a strong beat
  [wiki-cadence].
- **Tendency tones.** Some notes lean: 7 up to 1, 4 down to 3, ♭6 down to 5 in minor [wiki-leading-tone,
  wiki-voice-leading]. A melody that stops on a leaning note sounds unfinished.
- **Melodic forces** (Larson, via Hatten): *gravity*, notes tend to descend to a stable note; *magnetism*,
  unstable notes move to the nearest stable note, harder when closer (a semitone pulls more than a tone);
  *inertia*, a pattern tends to continue. An upward leap goes against all three, so it sounds like effort and
  usually steps back down [mto-hatten-2012-musical-forces].
- **Expectation** (Huron, via reviews): the brain rewards itself for predicting correctly, so the expected
  arrival feels good. Fully predictable music gives only modest satisfaction; good music balances predictability
  with a few placed surprises. Repeating a distinctive motive early and often gives the listener something to
  predict [mto-aversa-2009-huron-review]. Critics dispute its claim to universality
  [leonardo-zilberg-huron-review].
- **Tension** is how unfinished the music would sound if it stopped here. Listeners hear it from harmony,
  melodic contour, loudness, tempo and note density; contour dominated in one large study
  [wagner-tension, second-hand, weak].
- **Phrases.** A phrase is "a relatively complete thought that exhibits trajectory toward a goal" and ends with
  a cadence; usually 4 or 8 bars [omt2-3-01, omt2-3-02]. Two classic shapes:
  - *sentence*: a short idea, its repeat, then a faster, fragmented drive to the cadence;
  - *period*: a question phrase ending on a half cadence, then an answer that starts the same way and ends with
    a full stop.
  Before an arrival, music "brakes": longer notes, slowing, softer [mto-hatten-2012-musical-forces].
- **Leaving home and coming back.** A short visit to another chord's own dominant (tonicization) or a real key
  change (modulation) sets a nearer goal; returning home closes the larger arc [omt2-4-14, omt2-4-15].

## What this says about our drafts

The report-card complaints map onto the theory almost word for word (*inference*, with measurements from
`exp_output/song_spec/analysis/phrase_ends.py`, eight drafts, one listener):

- **"Notes end abruptly", "a collection of words":** phrase-final notes need length or a rest, and phrases need
  4-8 bars of trajectory. The two Kimi drafts that drew "abrupt words" have a median note of 0.25 s and 52-65 %
  of notes shorter than 0.4 s. Part of it is also the preview renderer: every tone decays and has an 80 ms
  release, so even long notes sound detached.
- **"Unfinished sentences", "does not know where it is going":** phrases need a cadence (melody and chord
  landing together) and question-answer pairing. Both Kimi drafts end the song on the home note over the
  dominant chord (G7 in C minor, E7 in A minor), which is an unresolved ending.
- **"Ends too abruptly":** no outro and no braking: the last note arrives at full speed and stops.
- **"A bit simple":** no accented passing dissonances (appoggiaturas, suspensions) and little motivic
  repetition and variation.
- **Not explained:** the top-rated YuE2 drafts end only 12 % of their lyric lines on the home note, and the
  cadence count does not order the eight ratings. Eight songs and one listener are too few to tell; contour
  and motive may matter more than textbook cadences in this sample.

Our scorer already has `cadence` and `line_ends` features, but they are lenient (half-cadence credit, any long
note counts). The rules in `notes-motion.md`, *Diagnosis rules*, are more specific and checkable.

## Grading without a musician's ear

Three layers, cheapest first. None replaces Kirill's ears; they make his listening count for more.

**1. Theory checks on the spec, no listening.** Turn the diagnosis rules into a phrase checker that reports
plain-language findings ("line 3 ends on a short note over the dominant chord"). The rules with the best
support [notes-motion]:
- each phrase ends with a cadence: final note on a strong beat, long or followed by a rest, on a stable degree
  over I or V;
- the song ends on 1 over I, approached by step, with the music slowing before it;
- phrases are 4 or 8 bars and pair as question (half cadence) and answer (full cadence);
- leaning notes resolve (7→1, 4→3); leaps step back;
- a motive recurs, the first time within the opening phrase.
The thresholds should come from real songs, not from us: measure the same features on a corpus of real
melodies (art songs and folk songs from the earlier symbolic research, e.g. OpenScore Lieder) and report each
draft against that distribution (for example "65 % of notes are short, against X % in real ballads", with X measured, not assumed).

**2. Learned judges on the rendered audio.** Open models trained on professional ratings:
- **SongEval** (2025): five scores per song (coherence, memorability, naturalness of vocal breathing and
  phrasing, clarity of structure, musicality), from 16 trained annotators on 2,399 full songs. Its predictor
  correlates about 0.91 with the annotators; Audiobox Aesthetics manages 0.41-0.66 on the same ratings.
  Licence CC BY-NC-SA (non-commercial) [songeval-2025].
- **SongBench** (Tencent, 2026): seven dimensions including Melody and Structure, about 0.78-0.82 per song
  against experts [songbench-2026].
- **TuneJury** (2026): a pairwise preference model, "which of these two clips do listeners prefer"
  [open-pref-metric-2026].
These judge full rendered songs, not plain-tone previews, so they fit the YuE2 renders and later the stem
pipeline. First check whether they agree with Kirill's ratings before trusting them.

**3. Listening a non-musician can do reliably.**
- **Compare pairs, not scores.** "Which of these two sounds more like a finished sentence?" is easier and more
  consistent than a 1-5 scale; a ranking falls out of many pairs (Bradley-Terry). Large music studies now use
  pairwise votes [grotschla-2025-human-preference].
- **Ask concrete questions per line:** does this line sound finished? could you hum it after two listens?
  does the song end, or stop?
- **Put anchors in the pack:** one real melody rendered the same way (the ceiling) and one deliberately broken
  draft (the floor), so the scores mean the same thing each time.
- **Fix the preview:** legato tones that sustain for the written length, a voice-like sound, and no padding
  silence.

## Next steps

Superseded by the plan in `2026-12-20-melody-grading-prior-art.md` (prior art found for most of this).


1. Build the phrase checker (layer 1) and calibrate it on a real-melody corpus; check it against Kirill's eight
   ratings.
2. Run SongEval and SongBench on the 16 YuE2 renders; compare with the ratings.
3. Redo the preview renderer (legato, voice-like) and the pack format (pairs, line questions, anchors).
4. Feed the checker's findings back into drafting: a draft must pass it before a listening pack.

## Results: the checker, SongEval and a sung preview

Same day, after the plan above. Eight drafts and one listener: everything here is a hint, not a finding.

**Phrase checker** (`scripts/music_spec/phrase_check.py`, corpus `phrase_corpus.py`). Calibrated on 8,240
Essen folk songs (47,858 phrases, each notated line a phrase) and 364 Bach chorales (2,219 phrases, a fermata
ends a phrase). Per line it flags a measure when at most 15 % of real phrases are at or below it: the last
note plus the breath after it, the last note against the line's median note, the line length in bars. The
yes/no habits (end on a beat, end on 1/3/5, reach the last note by step, end over I or V) are judged per song,
because real songs break each of them now and then: a quarter of real phrases end with a leap.

- On real songs it flags 24 % of folk-song phrases and 8 % of chorale phrases; 32 % and 19 % of songs get a
  habit finding. It is a noisy instrument.
- On the eight rated drafts it flags 0-8 of 8 lines. Your favourite (YuE2 ru_s5, 5/5, "probably the best")
  gets the most flags: every line shorter than real phrases, few lines ending over I or V.
- The one measure where every draft sits apart from real songs: short notes (under half a beat). Real songs:
  median 5 %; our drafts 29-66 %, the two Kimi drafts 65-66 %.
- Spearman correlation with the ratings (n = 8, nothing significant): SongEval clarity and naturalness +0.53,
  share of short notes -0.44, repetition +0.36; the checker's own measures near zero
  (`exp_output/song_spec/analysis/grading_vs_ratings.winners-2026-12-20.json`).
- A subagent review (`exp_output/song_spec/review/subagent-review-phrase-check.md`, 13 probes) found the
  first version's flags almost never fired (strict `<` against a tied 10th percentile), repetition and leap
  measures crossed line breaks, and the half-cadence credit applied to drafts but not to the chord-less folk
  corpus. All fixed before the numbers above; "ends on a strong beat" became "ends on a beat", because 15 % of
  real songs (2/4 and 6/8 tunes) had no line ending on a downbeat or mid-bar beat.

So phrase endings, as textbooks define them, do not explain the ratings. The user then pointed out that all
of this is well-studied ground (expectation models such as IDyOM, phrase segmentation, lyric-to-melody systems
and their metrics); a prior-art survey is under way before anything more is built here. Either the corpus is the wrong yardstick
(folk songs and chorales, not pop ballads), or the ratings followed something else: the preview, the lyrics'
fit, or the melody's shape. The checker stays useful as a floor (it catches a song stopping on a short note or
ending over V), not as a judge.

**SongEval** on the 16 YuE2 renders (mean of its five 1-5 scores; `exp_output/song_spec/songeval/result.json`):

| Pool | SongEval mean (range) | Kirill's blind mean |
|---|---|---|
| YuE2 N=16 | 4.41 (4.31-4.46) | 5.0 |
| YuE2 N=3 | 4.27 (4.11-4.38) | 3.5 |
| Claude | 4.20 (3.98-4.33) | 4.75 |
| Kimi | 4.06 (3.92-4.21) | 3.75 |

It agrees on the top pool and puts Kimi last; it disagrees on YuE2 N=3. It scored the full YuE2 renders, while
you heard plain previews of the specs, so the two are not judging the same audio. Licence CC BY-NC-SA: fine
for research, not for a product.

**Sung preview.** The old preview played each note as a piano-like tone that decays and fades out within its
own length; at a median note of 0.25 s (Kimi) that is a string of blips. The new default sings each lyric
line as one continuous "ah" with glides, a slight vibrato on held notes and breaths only at rests and line
ends; files are no longer padded with silence. A new blind pack of the same eight drafts in a new order
(`listening/winners-sung-2026-12-20/`, ratings.csv with three extra questions: ends finished, hummable, most
unfinished line) tests whether "abrupt words" came from the melodies or from the preview.

## Gaps

- Larson's book and data, Huron's book, Farbood's tension model and the Plomp-Levelt consonance curve are known
  here only second-hand or by citation; fetch them before leaning on details.
- The corpus is folk songs and chorales; no pop or ballad melodies with phrase marks were found in a free
  corpus yet. Keys of folk tunes are estimated (Krumhansl-Schmuckler), and modal tunes fool it: only 68 % of
  Essen songs "end on 1" by that estimate, against 84 % of chorales.
- "Put the climax about two thirds of the way through" is common advice but in none of the saved sources.
- The Navarro 2020 tension paper fetch hit a captcha; the saved "Farbood" PDF is actually Wagner's 2014
  seminar survey.
