# Content review of the eight new lessons (2026-12-25)

Checked: all texts against `umka-jazz`, `umka-blues`, `umka-genres` (`song.json`, all versions used), the exported
`umka-jazz-en` original, and the English leads for what is not exported yet. Not checked: nobody listened. The remarks on
how the genre recordings sound rest on the captions and the genre scan, not on hearing.

Probes: `probe_lesson_texts.py` (prints a lesson's texts, en and ru side by side; it leaves
out the replies), `probe_song_dump.py` (prints a song version bar by bar: chords, syllables, pitches, places).

Order inside each lesson: must fix, should fix, taste. "EN" / "RU" = exact replacement.

## phrase-ends

Music, bars, chords and quoted words are right («сейчас» / "go" are the last words of bar 10; bar 26 ends on B7).

**MUST: explanation[1] ru.** Now: «...тянет домой, и дом наступает не только в мелодии: голос приходит на ми...». Unnatural, says
something the English does not, and «дом наступ» is on the banned list in `test_lessons.py`, so the test will fail once
all songs exist.
- RU: «Вариант A — точка. Доминанта, B7, тянет домой, и музыка туда приходит: голос останавливается на ми, а ансамбль играет аккорд, построенный на ми.»

**SHOULD: choices[0].reply, both.** "one of the two does something else, or both" is a riddle; «поступает иначе» too. In B both change, in C only the band.
- EN: "In A the voice and the band come home together. Now play B and C: in B neither of them comes home, in C only the voice does."
- RU: «В варианте A голос и ансамбль приходят домой вместе. Теперь включите B и C: в B домой не приходит никто, а в C — только голос.»

**SHOULD: choices[1].reply ru.** «услышите, как этот последний шаг сделан» is a calque.
- RU: «Вариант B останавливается, но на полпути: голос замирает на шаг выше главной ноты, а аккорд под ним тянет дальше. Включите сразу после него A: там этот последний шаг есть.»

**Taste: explanation[3] ru**, «поэтому спора между ними нет» (between what?): «поэтому голос с ансамблем не спорит».
**Taste: explanation[4]**, "In all three versions the same endings come back" can be read as "all three endings in each".
- EN: "Each version ends its other verses the same way, in bars 18 and 34." RU: «В каждом варианте так же заканчиваются и другие куплеты, в тактах 18 и 34.»

Export note, not a text: in the Russian `song.json` on disk Cmaj7 in bar 10 of `surprise` is still labelled "home" / «дом». It must be
re-exported (a test covers it).

## major-minor

**MUST: check_answer, both.** "after the major verses of B the contrast is smaller" is not true in general. E minor to G major keeps
the same notes and only moves home; E major to G major changes three of the seven notes (G#, C#, D#). What is smaller is only the
change of mode. "Like a bright room" is also decoration, and the Russian does not say it.
- EN: "The middle part, bars 19 to 26. It is in G major in both versions. In A both the home note and the mode change there. In B only the home note changes: the mode stays major."
- RU: «Середина, такты с 19-го по 26-й. В обоих вариантах она в соль мажоре. В варианте A там меняются и главная нота, и лад. В варианте B меняется только главная нота, а лад остаётся мажорным.»

**SHOULD: explanation[1], both.** "the tune leaves the same place": it does not. The tune starts on G in A and on G# in B; only the end is
the same. "Only the light on the way" / «освещение по дороге» is flowery.
- EN: "Home does not move. In both versions the verse ends on E, over a chord built on E. Only some of the notes around it are different."
- RU: «Главная нота остаётся той же. В обоих вариантах куплет заканчивается на ноте ми, и аккорд под ней тоже построен на ми. Другие только некоторые ноты вокруг неё.»

**SHOULD: choices[0].reply, both.** "many ears hear that as more light" is a claim about what people hear; «слышится как больше света» is a calque.
- EN: "A can sound cheerful: it is quick and it swings. Its verses are in minor, though. Play B again: some notes there are a semitone higher. Compare the mood once more."
- RU: «Вариант A и правда может звучать бодро: он быстрый, со свингом. Но куплеты в нём минорные. Включите ещё раз B: некоторые ноты там на полутон выше. Сравните настроение ещё раз.»

**SHOULD: choices[1].reply ru.** «на тон темнее»: «тон» is a musical term, and this lesson is about semitones.
- RU: «В варианте B куплеты мажорные. Включите ещё раз A и заметьте, как те же слова звучат чуть темнее.»

**SHOULD: explanation[3], first sentence, both.** "Minor and major are neighbours" says nothing exact.
- EN: "Minor and major also have something in common." RU: «Есть у минора с мажором и общее.»

**SHOULD: explanation[0], both.** "the smallest step there is": the blue-notes lesson says that singers land between the keys. Also «на полутон, самый маленький шаг» is in the wrong case.
- EN: "...and each moves by one semitone, the smallest step on a piano."
- RU: «...и каждая сдвигается всего на полутон — это самый маленький шаг на фортепиано.»

## blue-notes

**MUST: listen_for and choices[0].reply, both.** The text says that in B the voice "fits smoothly" and "the two agree". Computed: of
the 23 changed notes only 7 stand over E7, where A clashes and B fits. The other 16 stand over A7, where it is the other way
round: A's G is in the chord, B's F# is not. In the loop, bar 4 is such a bar. listen_for also gives the
definition of a blue note away before listening.
- listen_for EN: "The band is the same in A and B. Some of the voice's notes are different. Listen to how they sound against the chords."
- listen_for RU: «Ансамбль в A и B один и тот же, а некоторые ноты голоса разные. Слушайте, как они звучат вместе с аккордами.»
- reply EN: "In A, over the first chord, the voice sings a note just below one that the piano plays. Play B: there the voice sings the piano's note."
- reply RU: «В варианте A над первым аккордом голос поёт ноту чуть ниже той, что есть у фортепиано. Включите B: там голос поёт ту же ноту, что и фортепиано.»

**SHOULD: title, both.** The languages say different things, and «Ноты, которые спорят» gives the answer.
- EN: "The voice and the chord" RU: «Голос и аккорд»

**SHOULD: explanation[2], both.** "In most styles ... a mistake" is an opinion as a fact, the card below names jazz, rock and soul as using it, and the
Russian says «во многих», not "most".
- EN: "In some other styles a clash like that would sound like a mistake. In the blues it is wanted: the note rubs against the chord and gives the line its edge."
- RU: «В некоторых других стилях такое столкновение показалось бы ошибкой. В блюзе оно нужно: нота спорит с аккордом, и мелодия звучит острее.»

**SHOULD: term.meaning, last sentence, both.** "from there it went into jazz, rock and soul": jazz and soul are African American music themselves.
- EN: "It comes from African American music and is heard in blues, jazz, soul and rock."
- RU: «Она пришла из афроамериканской музыки; её можно услышать в блюзе, джазе, соуле и роке.»

**SHOULD: choices[1].reply, both.** «есть ещё и трение в голосе» is a calque; "Play it again" is unclear (A or B?).
- EN: "B has the chords and the form of a blues, so it is a blues too. In A the voice also rubs against the chord. Play A again and listen to “lost”."
- RU: «У варианта B блюзовые аккорды и форма, так что он тоже блюз. Но в варианте A голос ещё и спорит с аккордом. Включите A снова и послушайте слово «нас».»

**SHOULD: choices[2].reply, both.** Same "smallest step there is" against explanation[4]; a note is not «грубее».
- EN: "Each changed note moves by one semitone, the smallest step on a piano. Switch versions on “clicker”: in A the first syllable is lower and rubs against the chord."
- RU: «Каждая изменённая нота сдвинута всего на полутон — это самый маленький шаг на фортепиано. Переключайте варианты на слове «музее»: в варианте A ударный слог ниже и спорит с аккордом.»

Checked and right: 84 / 23 / 7 / 16, G and then G# on "the di-" and «но-завр» (bars 12-13), "lost", "clicker", «нас», «музее».

## swing

**MUST: choices[0].reply, both.** "comes late, close to the next tap": it does not. It comes at 0.59 of the beat (0.63 in the voice), just after the
middle, as explanation[1] says ("three fifths").
- EN: "In A the note between two taps comes a little after the middle. Play B: there it sits exactly in the middle."
- RU: «В варианте A нота между долями звучит чуть позже середины. Включите B: там она стоит ровно посередине.»

**MUST: explanation[2], both.** "In fast songs like this one": 132 is a medium tempo in jazz, not a fast one.
- EN: "How much longer is a matter of style and speed. Textbooks often write swing as two to one. The faster the song, the more even the two parts usually get. Here it is about three to two."
- RU: «Насколько длиннее — зависит от стиля и скорости. В учебниках свинг часто записывают как два к одному. Чем быстрее песня, тем обычно ровнее эти части. Здесь примерно три к двум.»

**SHOULD: choices[0], choices[1] and listening_question, en.** "A rocks" is slang for "A is great", and rock is a genre two lessons later.
- question EN: "In which one do you hear a lilt: long, short, long, short?" choices EN: "A has the lilt", "B has the lilt"

**SHOULD: check_answer, both.** "Only the notes between the taps move" contradicts explanation[3], where the whole voice comes later in A.
- EN: "No. Both versions run at 132 beats a minute, and your taps fit both. The notes between the taps move, the taps do not."
- RU: «Нет. В обоих вариантах 132 удара в минуту, и ваши удары подходят к обоим. Сдвигаются ноты между долями, а не сами доли.»

**Taste: term ru**, «почти весь джаз» is more than "most jazz": «Так играют бо́льшую часть джаза, многие блюзы и рок-н-ролл.»
**Taste: check ru**, «не останавливая ногу»: «не переставая отбивать».
**Taste: choices[2].reply**, "about a twentieth of a second": it is 0.041 s in the band and 0.061 s in the voice. Fine as "about".

## motif

**MUST: listen_for en.** The second line begins with "Ten" ("Ten remotes you'll never need them", bar 7). "In" opens bar 11, outside the loop.
- EN: "There are two lines here. The first is the same in A and B. Listen to how the second begins, on “Ten”."

**MUST: explanation[1], both.** "You meet them six times" is the answer to the check ("count how many times"). "After the second time you are already waiting"
is a claim about the listener.
- EN: "In A every line of the verses starts with the same four notes: G, E, B, G. They come back through the whole song, so there is time to remember them."
- RU: «В варианте A каждая строка куплетов начинается с одних и тех же четырёх нот: соль, ми, си, соль. Они возвращаются на протяжении всей песни, и их успеваешь запомнить.»

**SHOULD: explanation[3], both.** The question promises why a tune stays in the head, and the text never says this is one reason of several.
- EN: "The lines of B are not wrong. Each one fits its chords and ends well. They simply do not share a beginning. A figure that comes back is one of the things that make a tune easy to remember."
- RU: «В строках варианта B нет ошибок. Каждая подходит к своим аккордам и хорошо заканчивается. Просто у них нет общего начала. А фигура, которая возвращается, — одна из причин, почему мелодию легко запомнить.»

**SHOULD: choices[0].reply, last sentence, both.** "has nothing to do with the first" contradicts explanation[4] and the next reply: the rhythm is the same.
- EN: "In B the second line has other notes from the start." RU: «В варианте B у второй строки с самого начала другие ноты.»

**SHOULD: labels, both.** "Every line" is wrong for the middle part, whose lines start differently in A.
- EN: "Verse lines start with the same figure" / "Each verse line starts in its own way"
- RU: «Строки куплетов начинаются с одной фигуры» / «У каждой строки куплета своё начало»

**SHOULD: choices[0], choices[1] en.** The question is about the beginning, the answer says "the line". EN: "The beginning comes back in A" / "...in B".

**SHOULD: choices[2].reply, last sentence, both.** "they fit" can mean "fit the chord", which they do in B too. EN: "In A they match the voice, in B they don't." RU: «В варианте A они совпадут с голосом, в варианте B — нет.»

**SHOULD: term.meaning ru**, "or" is lost: «Она может вернуться точно такой же, выше, ниже или с новым концом.»

**Taste: explanation[2]**, the last sentence ("the ear gets both") adds nothing: cut it in both languages.

## form

**MUST: check and check_answer, both.** The check asks for the bar where the verse comes back; explanation[1] and [3] have both already said bar 27.
- check EN: "Play the whole song in A. The last verse starts with words you have already heard. Where was that?"
- check RU: «Включите всю песню в варианте A. Последний куплет начинается со знакомых слов. Где они уже звучали?»
- answer EN: "At the start of the first verse, in bar 3: “Rise, museum, shine, museum”. After that the words are new."
- answer RU: «В начале первого куплета, в такте 3: «бросьте пульты, бросьте флешки». Дальше слова новые.»

**SHOULD: listen_for, both.** It tells the listener that a new part begins and then asks where one can be heard. «музыка попала в другое место» is a calque.
- EN: "First you hear the end of a verse. Listen to what the tune does after it, in bar 19, from the word “Internet’s”."
- RU: «Сначала звучит конец куплета. Слушайте, что происходит с мелодией после него, в такте 19, со слова «связь».»

**SHOULD: question ru.** «зачем песне части?» is not what the English asks. RU: «Куплет, припев, середина: зачем нужна каждая часть?»

**SHOULD: choices[0].reply, last sentence, both.** "In B only the words are new" contradicts the next reply ("a slightly different rhythm"). EN: "In B the words are new, but the tune is the verse's." RU: «В варианте B слова новые, а мелодия — из куплета.»

**SHOULD: explanation[2], last sentence, ru.** «до неё так и не доходит» has no subject. RU: «В варианте B голос до неё не поднимается.»

Checked and right: verses in bars 3, 11, 27; the high E in bar 21 is the top note of A and is not reached in B; AABA; bars 19-26.

## words-tune

**MUST: check and check_answer, both.** "Which half?" is answered in explanation[0] ("In the first half of every verse line") and in the third reply.
- check EN: "Play the whole song in B. Are the words turned round in the middle part too, bars 19 to 26?"
- check RU: «Включите всю песню в варианте B. А в середине, в тактах с 19-го по 26-й, слова тоже спеты с неверными ударениями?»
- answer EN: "No. The middle part is sung as in A. Only the first half of each verse line is changed; after the short pause the words are natural again: “watch how Umka runs the show”."
- answer RU: «Нет. Середина спета так же, как в варианте A. Изменена только первая половина каждой строки куплета, а после короткой паузы слова снова звучат естественно: «всё в планшете, всё у вас».»

**SHOULD: explanation[0], both.** "the syllables have changed places on the tune" / «слоги поменялись местами»: the words stay in order, the notes are swapped.
- EN: "The words and the band are the same. In the first half of every verse line B swaps the notes in each pair of syllables: the stressed syllable gets the note of the unstressed one, and the other way round."
- RU: «Слова и партия ансамбля одни и те же. Но в первой половине каждой строки куплета в варианте B ноты в каждой паре слогов поменялись местами: ударный слог получил ноту безударного, а безударный — ноту ударного.»

**SHOULD: explanation[1], both.** True only for the first "museum" / «бросьте». The second has other lengths (in A 1.59 beats in English and 0.59 in Russian). EN: "the stressed syllable of the first “museum”". RU: «ударный слог первого «бросьте»».

**SHOULD: explanation[3], both.** A tendency as a fact, and the list is not complete (loudness, vowel).
- EN: "Music can bring out a syllable in three ways: put it on the beat, make it long, make it high. When all three pick the wrong one, the words can be harder to understand, even though every sound is there."
- RU: «Музыка может выделить слог тремя способами: поставить его на долю, сделать долгим, сделать высоким. Когда всё это достаётся не тому слогу, слова бывает труднее разобрать, хотя все звуки на месте.»

**SHOULD: term.meaning, both.** A claim about what listeners hear; the languages differ ("wrong note", «странную ноту»).
- EN: "In songwriting: how well the stresses of the words agree with the stresses of the music. When they agree, the words sound natural. When they don't, a word can sound strange even though every note is right."
- RU: «В песне — то, насколько ударения слов совпадают с ударениями музыки. Если совпадают, слова звучат естественно. Если нет, слово может звучать странно, хотя все ноты верны.»

**SHOULD: «вес» in explanation[4] and change_question ru** is a calque of "weight".
- explanation[4], last sentence RU: «А здесь музыка выделяет не тот слог.» EN: "Here the music brings out the wrong syllable."
- change_question RU: «Какие слоги должны попадать на доли во всей песне?» EN: "Which syllables should fall on the beats in the whole song?"

**Taste: choices ru**, «Как в речи — в A»: «Как в речи звучит A» / «Как в речи звучит B».
**Taste: choices[2].reply**, "someone with a strange accent": EN "In B the stresses are in the wrong places." RU «В варианте B ударения стоят не на своих местах.»

## genre

No must-fix. The captions given to the model match the instruments in explanation[1].

**SHOULD: the replies, both.** "made from the word “rock”" is not so: the description also named the instruments, as explanation[1] says. In the first reply "guess what the
other two were made from" is pointless, because the labels appear at the same moment.
- reply A EN: "A was meant to be rock: we asked for electric guitars and a loud drum kit. Now play B and C and compare the drums."
- reply A RU: «Роком и должен был стать вариант A: мы попросили электрогитары и громкие ударные. Теперь включите B и C и сравните ударные.»
- reply B EN: "B was meant to be pop. The two are close relatives. Compare the guitars and the drums in A." RU: «Вариант B задуман как поп. Эти жанры — близкие родственники. Сравните гитары и ударные в варианте A.»
- reply C EN: "C was meant to be bossa nova, a soft Brazilian style. Play A next and compare the guitars and the drums." RU: «Вариант C задуман как босса-нова, это мягкий бразильский стиль. Включите следом A и сравните гитары и ударные.»
  ("much heavier" promises what nobody has confirmed: the genre scan found that the sung guide thins the band.)

**SHOULD: explanation[2], both.** General habits stated as facts about these recordings; "push or float" / «и напирать, и плыть» is flowery.
- EN: "The second is the rhythm of the band. Rock usually stresses the second and fourth beats. Bossa nova is softer and more even, and its guitar plays shifted chords. So the same tune can sound driving or relaxed."
- RU: «Второе — ритм ансамбля. Рок обычно подчёркивает вторую и четвёртую доли. Босса-нова мягче и ровнее, а гитара в ней играет сдвинутые аккорды. Поэтому одна и та же мелодия может звучать и напористо, и спокойно.»

**SHOULD: explanation[3], both.** «звучание голоса и пространства: близко и тихо» is a calque, and voice and room are two things.
- EN: "The third is the sound of the voice: close and quiet, or loud and rough. A singer can change that without changing a note."
- RU: «Третье — звучание голоса: он может быть тихим и близким или громким, с хрипотцой. Для этого певцу не нужно менять ни одной ноты.»

**SHOULD: explanation[4] ru.** «Жанр — это общая привычка» and «верьте своему слуху» sound translated.
- RU: «Жанр держится на привычках музыкантов и слушателей, поэтому чётких границ у него нет. Нейросеть выучила эти привычки по записям и попадает в жанр не всегда. Если какой-то из трёх вариантов вас не убедил, доверяйте своему слуху.»

**SHOULD: explanation[0] ru.** «спетую партию» → «Одну и ту же партию голоса мы трижды дали музыкальной нейросети.»

## All lessons

- British spelling and terms are right, and no term breaks the glossary table.
- In three lessons (motif, form, words-tune) the explanation gave away the answer to the check. A test could look for the
  answer's bar numbers in the explanation.
