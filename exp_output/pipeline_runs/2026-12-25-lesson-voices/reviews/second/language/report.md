# Second language review of the eight new lessons

Commit 109c5e6c, read in the order of `index.json`. All 16 phone screenshots and one wide one per lesson were looked at. Nobody listened: remarks on what is heard rest on the written notes. I read `lessons-content-review.md` only after forming these findings.

"New" = not in that review. "Follow-up" = the published wording came from that review and still has a problem.

## Summary

- The texts are good: natural Russian, plain English, the same meaning, neutral «вы», «ё» everywhere, correct quotation marks.
- Two must-fix findings. Both are new.
- Every must-fix text of the earlier review is in the published files. None is open.

## Must-fix

### words-tune, `check` (both languages): the button plays the wrong version (new)

Quote: "Play the whole song in B." / «Включите всю песню в варианте B.»

The button right under this text always starts version A (`Lesson.tsx`: `engine?.setVariant(variants[0].id)`). A visitor who presses it hears correct stresses and concludes the wrong thing.

- EN: "Play the whole song and switch to B. Are the words sung against their stresses in the middle part too, bars 19 to 26?"
- RU: «Включите всю песню и переключитесь на вариант B. Неверные ударения остаются и в середине, в тактах 19–26?»

### major-minor, score picture (Russian): a word is broken (new)

Quote: «остановк / а» at 360, «останов / ка» without a hyphen at 1280, bar 6, on the first view of the score.

The ◆ mark takes the space the last letter needs. Take the mark out of the text line (`ScoreStrip.tsx`), for example into the top right corner of the block: `absolute top-0.5 right-1`. By my estimate the word then fits in one line at both widths; check with a screenshot. If it does not, set this label at 0.75rem. The word itself should stay: it is in the glossary.

## Should-fix, all lessons

### The right answer is almost always A (new)

The fitting answer is A in 7 of the 8 new lessons and 10 of all 11 (only major-minor has B). By the fourth lesson a visitor can answer without listening. Swap the versions in two or three lessons, for example swing, motif and form. The letters in the replies, explanations and checks must be swapped too, and the "Try your ear" button starts the first version, so the checks of motif and form would then need "switch to B" as above.

## phrase-ends

**Should-fix, `explanation[0]`, both (new).** "There A has the chord Em6, B has B7 and C has Cmaj7." The version letters collide with the chord letters, and a beginner learns nothing from the names. In Russian «В нём» is also a stumble after «До такта 10 строка одинакова».
- EN: "The line is the same up to bar 10. There, in version A, the band plays the home chord, Em6. In version B it plays the dominant, B7. In version C it plays another chord, Cmaj7. In B the last sung note changes as well."
- RU: «До такта 10 строка во всех вариантах одинакова. В такте 10 ансамбль играет разное: в варианте A — домашний аккорд (Em6), в варианте B — доминанту (B7, он же H7), в варианте C — другой аккорд (Cmaj7). В варианте B меняется и последняя спетая нота.»

**Should-fix, `listen_for`, both (new).** The question asks about a "phrase" / «фраза», the text speaks of a "line" / «строка», and nothing connects them.
- EN: "A phrase in music is like a line of a verse. Listen to the last word of this one, “go”, and to the band under it. Has the music arrived, or does it want to go on?"
- RU: «Фраза в музыке — как строка в стихах. Слушайте последнее слово этой строки, «сейчас», и ансамбль под ним. Музыка успокоилась или просит продолжения?»
- This also replaces «Музыка пришла на место», a calque of "has arrived"; «успокаивается» is the word of the first lesson.

**Should-fix, `choices[2].reply`, both (new).** "so you heard something real" is odd English. «так что вы не ошиблись» hints that others did.
- EN: "In C the voice does come home. Listen to the band under it: it goes somewhere else."
- RU: «В варианте C голос действительно приходит домой. Послушайте ансамбль под ним: он уходит в другую сторону.»

**Should-fix, `choices[0].reply` ru (follow-up).** «в B домой не приходит никто, а в C — только голос»: on the page Latin B looks like Cyrillic «В», so the reader sees «в В домой».
- RU: «В варианте A голос и ансамбль приходят домой вместе. Теперь включите B и C: в варианте B домой не приходит никто, а в варианте C — только голос.»

**Minor, `explanation[2]` ru (new).** «Тяга осталась без ответа» is a calque of "the pull is not answered".
- RU: «Вариант B — запятая. Ансамбль остаётся на доминанте, а голос ждёт на фа-диезе, на шаг выше главной ноты. Аккорд тянет домой, но не приводит туда, и слух ждёт следующей строки.»

**Minor, `explanation[3]` en (new).** "so nothing rubs": the image has not been explained yet.
- EN: "E is a note of that chord too, so the voice and the band still fit together."

**Minor, `term.meaning` en (new).** "The chords ... and with them how final the ending sounds" is loose grammar, and Americans say "period".
- EN: "The last chords of a phrase, usually two. They decide how finished the phrase sounds. Cadences do for music what full stops (in the US, periods) and commas do for a text."

**Minor, `check_answer` ru (new).** «...тянет домой. Домой музыка возвращается...» repeats the word.
- RU: «Запятой. Середина останавливается на B7, аккорде, который тянет домой. А приходит туда музыка только в такте 27, вместе с последним куплетом.»

Keep: full stop, comma, surprise; "The tune has ended, and the music has not"; the check.

## major-minor

**Should-fix, `explanation[4]`, both (new).** The lesson asks which version is brighter but never says that major usually counts as the brighter mode. That is the glossary's own plain image for the term.
- EN: "Major is often called the brighter mode and minor the darker one. But “major is happy, minor is sad” is only a rule of thumb. Speed, rhythm and words count too: A is in minor, and it is hardly a sad song."
- RU: «Мажор часто называют светлым ладом, а минор — тёмным. Но «мажор весёлый, минор грустный» — правило очень приблизительное. Скорость, ритм и слова тоже важны: вариант A минорный, но грустной эту песню не назовёшь.»

**Should-fix, `choices[0].reply`, both (follow-up).** "it swings" / «со свингом» comes three lessons before swing is explained.
- EN: "A can sound cheerful: it is quick and lively. Its verses are in minor, though. Play B again: some notes there are a semitone higher. Compare the mood once more."
- RU: «Вариант A и правда может звучать бодро: он быстрый и живой. Но куплеты в нём минорные. Включите ещё раз B: некоторые ноты там на полутон выше. Сравните настроение ещё раз.»

**Should-fix, `explanation[2]`, both (new).** "Count up from home" gives no way to count: a beginner cannot see why G is the third note. «Ступень» needs its gloss again.
- EN: "The third note of the key decides. Count up from home. In A: E, F#, G. That G is three semitones above E, and it makes the key minor. In B: E, F#, G#. That G# is four semitones above E, and it makes the key major."
- RU: «Всё решает третья ступень (нота) тональности. Отсчитайте её от дома. В варианте A: ми, фа-диез, соль. Соль на три полутона выше ми, и лад минорный. В варианте B: ми, фа-диез, соль-диез. Она на четыре полутона выше ми, и лад мажорный.»

**Minor, `change_question` ru (new).** «В каком ладу» makes one think of «быть в ладу».
- RU: «Какими должны быть куплеты во всей песне: минорными или мажорными?»

Keep: "Minor borrows it" / «Минор берёт её взаймы»; the check, which has a clear answer.

## blue-notes

**Should-fix, `choices[0]` and `choices[1]` ru (new).** «Больше похож на блюз A» reads as "more like the blues called A".
- RU: «A больше похож на блюз» and «B больше похож на блюз»

**Should-fix, `term.meaning`, both (new).** «ниже, чем она стоит в мажоре» is clumsy; in English "the third, the fifth or the seventh" does not say of what.
- EN: "A note sung or played a little lower than in the major scale. Most often it is the third, fifth or seventh note of the scale. It comes from African American music and is heard in blues, jazz, soul and rock."
- RU: «Нота, которую поют или играют чуть ниже, чем положено в мажоре; чаще всего это третья, пятая или седьмая ступень. Она пришла из афроамериканской музыки; её можно услышать в блюзе, джазе, соуле и роке.»

**Minor, `explanation[4]` ru, second sentence (new).** «Наш голос точно берёт нижнюю ноту» can mean "surely takes".
- RU: «Голос в нашей песне берёт ровно нижнюю ноту, так что здесь эта идея в самом простом виде.»

**Minor, `listening_question` ru (new).** The English has "to you", the Russian does not.
- RU: «Какой вариант, по-вашему, больше похож на блюз?»

Keep: "major and minor sound at the same moment"; "rough in one bar and smooth in the next"; «спорит с аккордом».

## swing

**Should-fix, `listening_question` ru (new).** «музыка покачивается: длинно, коротко?» does not hold together, and the pattern is not repeated as in English.
- RU: «В каком варианте слышно покачивание: длинная, короткая, длинная, короткая?»

**Should-fix, `choices[0]` and `choices[1]` ru (new).** «Покачивается A» sounds comic.
- RU: «Покачивание слышно в A» and «Покачивание слышно в B»

**Should-fix, `choices[2].reply`, both (new).** The visitor says the "and", so it cannot be "in the middle in B" and "later in A". What moves is the band's note.
- EN: "At this speed the difference is about a twentieth of a second. Count “one-and two-and” evenly with the taps. In B the notes between the taps fall on your “and”, in A they come a little after it."
- RU: «При такой скорости разница около двадцатой доли секунды. Считайте ровно вместе с пульсом: «раз-и, два-и». В варианте B ноты между долями совпадают с вашим «и», в варианте A звучат чуть позже.»

Keep: the difference between swing and syncopation, "the taps do not"; «Так играют бо́льшую часть джаза».

## motif

**Should-fix, `explanation[2]` en (new).** "The first one goes on to A" comes straight after "In A every line ...": version A and the note A cannot be told apart.
- EN: "But the line does not repeat itself whole. After those four notes the first line goes on to the note A, and the second jumps higher, to the note C."

**Should-fix, `labels`, both (follow-up).** "figure" / «фигура» appears before it is explained, and «с одной фигуры» can be read as "with a single figure".
- EN: "Verse lines start with the same notes" / "Each verse line starts in its own way" (second one unchanged)
- RU: «Строки куплетов начинаются одинаково» / «У каждой строки куплета своё начало» (second one unchanged)

**Should-fix, `explanation[0]` ru, second sentence (new).** «В варианте B другие 51 из 122 спетых нот» is hard to parse.
- RU: «В варианте B изменена 51 нота из 122.»

**Should-fix, `check` en (new).** "come back ... the first time included" contradicts itself. The Russian is clear.
- EN: "Play the whole song in A and count how many lines start with these four notes. Count the first line too."

**Minor, `explanation[1]`, both (follow-up).** "through the whole song" / «на протяжении всей песни» is not true of the middle part, as the check answer says.
- EN: "They come back in every verse, so there is time to remember them."
- RU: «Они возвращаются в каждом куплете, и их успеваешь запомнить.»

**Minor, `explanation[4]` ru, second sentence (new).** «один ритм» can mean "one rhythm"; the glossary term is «ритмический рисунок».
- RU: «Мотивом может быть и сам ритмический рисунок, даже если ноты меняются.»

**Minor, score picture, both (new).** The first view shows bars 3 to 6, where nothing differs, while the legend explains diamonds that are not there. Either show that legend line only when a marked note is on screen, or add to `explanation[0]`:
- EN: "The changed notes are marked from bar 7 on."
- RU: «Изменённые ноты отмечены начиная с такта 7.»

Keep: the title and question in both languages; the reply about humming; the hook.

## form

**Should-fix, `term.meaning`, both (new).** It says what the letters are not, but never says which letter is which part.
- EN: "Two verses, a contrasting middle, and the verse again. The letters name the parts: A is the verse, B is the middle. They have nothing to do with our versions A and B. Many jazz standards are built like this. The middle is also called the bridge, or the middle eight, because it often lasts eight bars, as it does here."
- RU: «Два куплета, контрастная середина и снова куплет. Буквы обозначают части песни: A — куплет, B — середина. С нашими вариантами A и B они не связаны. Так построены многие джазовые стандарты. Середину называют ещё бриджем; часто, как и здесь, она длится восемь тактов.»

**Should-fix, `explanation[1]`, both (new).** The page asks what each part is for. For the verse it only says what it is.
- EN: "A verse is a tune that comes back with new words: it carries the story on. This song has three verses: they start in bars 3, 11 and 27."
- RU: «Куплет — это мелодия, которая возвращается с новыми словами: он ведёт рассказ дальше. В этой песне три куплета: они начинаются в тактах 3, 11 и 27.»

Keep: "A return needs a departure" / «Чтобы вернуться, нужно сначала уйти»; four answer choices; the check.

## words-tune

**Should-fix, `choices[0]` and `choices[1]` ru (follow-up).** «Как в речи звучит A» reads as "how A sounds in speech".
- RU, in the form of the older lessons: «В варианте A» and «В варианте B».

**Should-fix, `choices[1].reply` en (new).** In B the first syllable of "museum" is on the beat and long too, so “mu-se-UM” shows only half of it.
- EN: "Try speaking along with B, in time with the singer. You will find yourself saying “MU-se-UM”. Then do the same with A."

**Minor, `explanation[1]`, both (new).** "before the beat" does not say which beat.
- EN: "In B it is squeezed in just before the next beat, for less than half a beat. The syllable after it takes that beat instead and is held for more than a beat and a half."
- RU: «В варианте B он втиснут перед следующей долей и длится меньше половины доли. На саму эту долю попадает соседний, безударный слог, и тянется он больше полутора долей.»

**Minor, `explanation[3]` en (follow-up).** English "in three ways", Russian «по-разному». The Russian is safer: loudness counts too.
- EN: "Music can bring out a syllable in different ways: put it on the beat, make it long, make it high. When all of these pick the wrong one, the words can be harder to understand, even though every sound is there."

**Minor, `title` ru (new; seen only in the browser tab).** «Слова на мелодии» is a calque of "Words on a tune".
- RU: «Слова и мелодия»

Keep: saying the line aloud first; «бросьте́ пульты́»; the paragraph on syncopation.

## genre

**Should-fix, `choices[0].reply`, both (follow-up).** "we asked for electric guitars": asked whom? The music model is named only further down.
- EN: "A was meant to be rock: we asked a music model, a computer program, for electric guitars and a loud drum kit. Now play B and C and compare the drums."
- RU: «Роком и должен был стать вариант A: мы попросили у музыкальной нейросети электрогитары и громкие ударные. Теперь включите B и C и сравните ударные.»

**Should-fix, `explanation[0]` en (new).** "music model" is not explained; the glossary gives "a program".
- EN: "We gave one singing part three times to a music model, a program that makes recordings. The notes, the words and the speed were the same. Only a short description of the band was different: rock, pop or bossa nova."

**Should-fix, `explanation[2]`, both (follow-up).** "shifted chords" / «сдвинутые аккорды»: shifted from where? The visitor already knows syncopation.
- EN, third sentence: "Bossa nova is softer and more even, and its guitar often plays chords between the beats: that is syncopation."
- RU, third sentence: «Босса-нова мягче и ровнее, а гитара в ней часто берёт аккорды между долями: это синкопы.»

**Should-fix, interface, `i18n.ts`, `genres.bossa` ru (new).** «Босанова» is on the glossary's "do not write" list, and the lesson writes «Босса-нова».
- RU: «Босса-нова»

**Minor, `explanation[1]` ru (new).** «с искажённым звуком» sounds like a fault, and «шейкер» makes one think of cocktails.
- RU: «...электрогитары с хриплым, перегруженным звуком и громкие ударные, ... гитару с нейлоновыми струнами и лёгкий шейкер (погремушку).»

**Minor, `explanation[4]` en (new).** "does not always hit them": one does not hit a habit.
- EN: "A model has learned these habits from recordings and does not always get them right."

Keep: "That is a fair answer" / «И такой ответ возможен»; "trust your ear"; the check.

## Layout

- Must-fix: «остановка», above.
- Minor (new): endings are torn off at the hyphen on wide screens: «по 26- / й» (motif), «фа- / диезе» (phrase-ends), «рок-н- / ролл» (swing); on the phone «босса- / новы» (genre). Write «такты 19–26» instead of «такты с 19-го по 26-й» in major-minor, motif and words-tune (also in the older home and syncopation), and use the non-breaking hyphen (U+2011) in the other words.
- Minor (new): English texts mix straight apostrophes ("don't", "voice's") with curly quotation marks and curly “Internet’s”. Use ’ everywhere. The older lessons have the same.
- Nothing else is cut or overlapping. Labels fit their keys at both widths.

## Earlier review: what is open

- Must-fix: nothing. All its must-fix texts are published word for word or with the same meaning.
- One should-fix was applied differently: words-tune `explanation[3]` ru has «по-разному» instead of «тремя способами». I would keep that and change the English.

## Before editing

`Lesson.tsx` saves an answer as the English text of the choice. None of the changes above touches an English choice, so saved answers stay comparable. Swapping versions A and B would change that.
