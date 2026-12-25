# Second theory and sound review of the eight new lessons (commit 109c5e6c)

Read only. Nobody listened: "measured" means computed from the published .m4a stems, from the scores in `song.json`, or
from the MIDI the band was played from (`playground/pipeline/work/<song>/builds/<version>/midi/piano.mid`).

## Must-fix

### phrase-ends: under the word the visitor is told to listen to, the band of A does not play home

- Field: audio of `original` (bar 10), against `listen_for` ("Listen to the last word of the line, “go”, and to the band
  under it"), `choices[0].reply` ("In A the voice and the band come home together") and `explanation[1]` ("home comes").
- What is wrong: bar 10 is labelled Em6. The band has E only on beat 1, before the word (E2, with C#3 and A3; no G and no
  B, so with the sung G it spells A7 over E). When "go" / «час» lands on beat 2 and is held to beat 3.6, the bass plays
  B1 and C#2, and the piano plays G3 A3 C#4 F#4: no E anywhere, and a tritone G-C#. On beat 4, just after the word, the bass plays F natural.
- Evidence (`home_under_word.out`, the same in both languages), pitch-class energy of the band stem under the word:
  - A: F# 36 %, C# 30 %, A 14 %, G 10 %, B 7 %, **E 0.2 %**
  - B: D# 65 %, A 16 %: a clear dominant
  - C: B 55 %, D 25 %, A 15 %, **E 2 %**. C has more of the home note under the word than A.
- Why it matters: the lesson's right answer is "A sounds finished because the band comes home". The symbols say so, the
  sound under the word does not. Rootless voicings and a walking bass are normal jazz, so some listeners will still hear
  home; a beginner has little to go on. An ear should confirm this before the re-export.
- Fix in audio (preferred): in the closing bars 10, 18 and 34 give the home chord its root and fifth where the word is
  sung (for example bass E2 on beats 1 and 3, piano G3 B3 C#4 E4), and no F natural on beat 4. Give B and C the same
  rhythm and density. The original band is shared with other lessons, so re-check those.
- Stop-gap in text, `listen_for`:
  - EN: "Listen to the last line, “every room is set to go”, and to the band as bar 10 begins, just before “go”. Has the music arrived, or does it want to go on?"
  - RU: «Слушайте конец строки, «каждый зал сейчас», и ансамбль в начале такта 10, перед самым последним слогом. Музыка пришла на место или хочет продолжения?»

### major-minor: the part that is "exactly the same" is not

- Field: `check`, "One part of the song is exactly the same in A and B" / «Одна часть песни в вариантах A и B полностью совпадает».
- What is wrong: the voice, the tune and the chord symbols of bars 19-26 are the same. The piano is not: in bars 19-21 of
  B it plays mostly an octave lower. Bar 20 in A: C4 D4 G4, then C4 D4 G4 B4, then C4 E4 F#4 B4; in B: D3 G3 C4, then
  C3 D3 G3 B3, then C3 E3 F#3 B3. The cause is voice leading from a different chord in bar 18.
- Evidence: `band_midi.py <song> original major 19 20 21`, both languages. Bars 22-26 are the same notes.
- A careful listener who is told to find an identical part meets a difference just where it begins.
- Fix in text:
  - EN: "One part of the song has the same tune and the same chords in A and B. Play the whole song and switch between them. Which part is it?"
  - RU: «В одной части песни у вариантов A и B одинаковы и мелодия, и аккорды. Включите всю песню и переключайте варианты. Какая это часть?»
- Or in audio: keep the original's piano for bars 19-26 of `major`.

## Should-fix

### blue-notes: the reply sends the visitor to a word with no chord under it

- Field: `choices[1].reply`, "In A the voice also rubs against the chord. Play A again and listen to “lost”" / «...послушайте слово «нас»».
- What is wrong: the piano plays E7 on beat 1 of bar 3 and stops at beat 2, exactly when "lost" / «нас» starts. The next
  chord comes when the word ends (beat 2.67). Under the word there is only the bass (C#2) and drums.
- Evidence: MIDI of bar 3; in the band stem the chord note D3 falls from -51 dB in the sounding chord to -79 dB under the word
  (`blues_clash.out`). A trace of G#3 stays, but it falls on the third overtone of the bass C#2.
- "one" (bar 5) and "clicker" / «музее» (bar 3, beat 3) do have G# under the sung G. "One" is held for a full beat over a fresh chord.
- EN: "B has the chords and the form of a blues, so it is a blues too. In A the voice also rubs against the chord. Play A again and listen to “one” in “not the one”."
- RU: «У варианта B блюзовые аккорды и форма, так что он тоже блюз. Но в варианте A голос ещё и спорит с аккордом. Включите A снова и послушайте слово «один».»

### words-tune: "long notes" in A, and "swaps the notes"

- Field: `choices[0].reply`, "In A the syllables you lean on when you speak also get the beat and the long notes. In B their neighbours get them."
- What is wrong: in A the first four syllables of the line are all one beat long, and all four stand on a beat, the
  unstressed too (bars 3 and 7). The stressed ones are longer only in the next two pairs.
- EN: "In A the syllables you lean on when you speak fall on the beat, and the tune is higher there. In B they are short and low, and their neighbours get the beat."
- RU: «В варианте A слоги, на которые вы опираетесь в речи, попадают на долю, и мелодия на них выше. В варианте B они короткие и низкие, а долю получают соседние слоги.»
- Field: `explanation[0]`, "B swaps the notes in each pair of syllables: the stressed syllable gets the note of the unstressed one, and the other way round."
- What is wrong: only the pitches are swapped. The lengths are new: A has 1.0 + 1.0 beats, B has 0.41 + 1.59. If the
  notes were swapped, both syllables would still last a beat.
- EN: "The words and the band are the same. In the first half of every verse line B swaps the pitches in each pair of syllables. It also makes the stressed syllable short and puts it before the beat, while the unstressed one gets the beat and more time."
- RU: «Слова и партия ансамбля одни и те же. Но в первой половине каждой строки куплета в варианте B в каждой паре слогов ноты поменялись высотой. Кроме того, ударный слог стал коротким и попал перед долей, а безударный получил саму долю и больше времени.»

### motif: a second thing comes back in B

- Field: `explanation[4]`, "One thing does come back in B as well: the rhythm at the start of the lines."
- What is wrong: every verse of B also ends with the same three notes, G F# E (bars 10, 18, 34), kept on purpose by
  `lesson_variants.py`. An attentive listener can hear that and be told it is not there.
- EN: "Two things do come back in B as well: the rhythm at the start of the lines, and the last three notes of each verse, G, F#, E. A rhythm alone can be a motif too, even when the notes change."
- RU: «Кое-что возвращается и в варианте B: ритмический рисунок в начале строк и три последние ноты каждого куплета — соль, фа-диез, ми. Мотивом может быть и один ритм, даже если ноты меняются.»

### genre: the voice is presented as part of the genre, but we asked for one and the same voice

- Fields: `explanation[3]` ("The third is the sound of the voice: close and quiet, or loud and rough") and `check_answer`
  ("The instruments, their rhythm and the sound of the voice change").
- What is wrong: all six captions, rock included, ask for "dry close-mic female vocal, minimal reverb, intimate". The visitor
  is led to look for a loud, rough rock voice that nobody asked for. Whether the voices differ I could not
  measure: the recordings are single mixes.
- EN explanation: "The third is the sound of the voice: close and quiet, or loud and rough. A singer can change that without changing a note. Here we asked for the same close, quiet voice all three times."
- RU explanation: «Третье — звучание голоса: он может быть тихим и близким или громким, с хрипотцой. Для этого певцу не нужно менять ни одной ноты. Здесь мы все три раза просили один и тот же голос, тихий и близкий.»
- EN check_answer: "The tune, the words and the speed stay, so the line goes on as if nothing had happened. The instruments and their rhythm change, and with them the genre."
- RU check_answer: «Мелодия, слова и скорость остались, поэтому строка продолжается как ни в чём не бывало. Изменились инструменты и их ритм, а вместе с ними и жанр.»

### genre: the difference may be too small for the question

- Field: `listening_question`, "Which one would you call a rock song?", and `choices[0].reply`, "compare the drums".
- Evidence: the raw scores of the project's genre judge (CLAP) put "bossa" first for all six published takes, the two rock
  ones included. Only relative to the other takes is rock the most rock-like. The judge is weak, and the project's note says so.
  In the English mixes I found no difference in hits per second (3.67, 3.73, 3.67) and no stronger beats 2 and 4 in rock.
  The Russian rock take does have more drum hits (2.9 a second against 1.1 and 1.3).
- This is a warning, not proof: the voice is in the mix and masks the drums. It needs ears, the English set first.
- The text already allows "none sounds like rock", so no wording is needed until someone has listened.

## Minor

- **phrase-ends, `choices[3].reply`**, "The difference is only in the last bar of the loop". The last bass note of bar 9
  differs too (D#2, A#1, C#2), a step into the new chord. EN "The difference is at the very end of the loop." RU «Разница только в самом конце отрывка.» The chord also changes one beat before "go", not on it.
- **phrase-ends, whole song.** B and C also change the piano introduction (bar 2: B7, Cmaj7 for Em6). `explanation[4]` names only
  bars 18 and 34. Add EN "The introduction changes in the same way, in bar 2." RU «Так же меняется и вступление, в такте 2.»
- **phrase-ends, performance.** In B the whole phrase of bars 9-10 is another take, not only its last note. Level and pitch match.
- **major-minor, labels.** "The verses in major": the introduction and the last two bars are major in B too. Acceptable; one clause in `explanation[0]` would be exact.
- **swing, `choices[2].reply`**, "about a twentieth of a second": measured 41 ms on the cymbal, which is the place the lesson
  points to. EN "about four hundredths of a second" RU «около четырёх сотых секунды».
- **genre, whole song.** Bar 1 is almost silent (-38 to -46 dB, about two seconds), so "Play the whole song" seems not to start.
- **genre, English pop.** One possible click at 30.8 s, outside the loop. Not confirmed by ear.

## Checked and right

- **Counts** in both languages: major 30 of 122, no-motif 51 of 122, blues 23 of 84 (7 up, 16 down).
- **Quoted words, bars and note names** in all eight lessons, both languages, except where listed above. Six returns of the motif; verses in
  bars 3, 11, 27; top note E5 in bar 21, not reached in B; "the di-" / «но-завр» is G then G#; bar 26 ends on B7.
- **Fairness of level**: versions of one lesson differ by at most 0.6 LU in the loop. The band stem is the same file in
  blue-notes, motif and words-tune. All versions of one song keep the tempo. Voices are new takes in major, straight, no-motif and wrong-stress, which cannot be avoided.
- **Sung pitch** (bars of each loop): nearly every note lies within 40 cents of the score. The exceptions are a few very short
  syllables. The changed notes of phrase-ends, major-minor and blue-notes, and "takes the lower one exactly", are right.
- **Swing**: cymbal off-beats at 0.59 of the beat in A and 0.50 in B, on-beats unmoved. The band's notes and velocities are the same. The
  voice on the beat is 22 ms later in A than in B, which fits "two hundredths of a second".
- **Blues over A7**: the piano's A7 voicing often has F# in it, so B's F# does not clash there.
- **Theory**: cadence names in both languages, the raised seventh borrowed by minor, third as the sign of mode, swing evening out with
  speed, swing against syncopation, AABA, the blue note, prosody. All acceptable to a careful teacher.
- **Genre**: instruments named in `explanation[1]` match the captions. Same guide, seed, words and tempo. 112 bpm in all, no lag
  between versions, so switching mid-line works. About nine sung notes in ten are right by the project's bench.
- **Listening questions**: each has an answer the text supports, and the replies fit their answers, with the exceptions above.

## Could not judge without ears

Whether A in phrase-ends feels finished in spite of its voicing; whether the genres are recognised; whether B in words-tune
sounds wrong or merely odd; how natural the voices are; how disturbing the cuts are. The click scan found none at the cuts.

## Against the first content review

- All its must-fix points are closed in the published texts.
- New here: both must-fix findings, motif endings, words-tune lengths, the genre voice and the CLAP warning, the silent bar, the introduction in phrase-ends.
- Corrects the first review: it listed "lost" / «нас» as right, and its own wording brought in "swaps the notes" in words-tune.
- It called "a twentieth of a second" fine as "about"; I would still change it.

## Files

`dump.py`, `levels.py/.out`, `band_midi.py/.out`, `pitch.py/.out`, `swing_onsets.py/.out`, `voice_lag.py/.out`, `blues_clash.py/.out`,
`home_under_word.py/.out`, `genre_audio.py/.out`, `clicks_genre.py/.out`, `progress.md`. The scripts that take a folder as first
argument need the .m4a files decoded to `<folder>/<song>/<name>.wav`. No web pages were fetched.
