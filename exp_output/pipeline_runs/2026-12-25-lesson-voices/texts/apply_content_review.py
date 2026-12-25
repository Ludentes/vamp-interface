"""Changes to the lesson texts after reviews/lessons-content-review.md. Run once, 2026-12-25."""
import json, re
from pathlib import Path
L = Path(__file__).resolve().parents[4] / "playground/public/lessons"
def put(name, field, en=None, ru=None):
    p = L / f"{name}.json"; d = json.loads(p.read_text()); at = d
    for k in re.findall(r"\w+", field): at = at[int(k)] if k.isdigit() else at[k]
    if en: assert at["en"] != en; at["en"] = en
    if ru: assert at["ru"] != ru; at["ru"] = ru
    p.write_text(json.dumps(d, ensure_ascii=False, indent=1) + "\n")
X = lambda i: f"explanation[{i}].text"
R = lambda i: f"choices[{i}].reply"
n = "phrase-ends"
put(n, X(1), None, "Вариант A — точка. Доминанта, B7, тянет домой, и музыка туда приходит: голос останавливается на ми, а ансамбль играет аккорд, построенный на ми.")
put(n, X(3), None, "Вариант C — неожиданность. Голос приходит домой, на ми, но вместо домашнего аккорда ансамбль играет Cmaj7. В этом аккорде тоже есть ми, поэтому голос с ансамблем не спорит. Мелодия закончилась, а музыка ещё нет.")
put(n, X(4), "Musicians call these a perfect, a half and an interrupted cadence (in the US: authentic, half and deceptive). Each version ends its other verses the same way, in bars 18 and 34.",
    "Музыканты называют такие окончания полным, половинным и прерванным кадансом. В каждом варианте так же заканчиваются и другие куплеты, в тактах 18 и 34.")
put(n, R(0), "In A the voice and the band come home together. Now play B and C: in B neither of them comes home, in C only the voice does.",
    "В варианте A голос и ансамбль приходят домой вместе. Теперь включите B и C: в B домой не приходит никто, а в C — только голос.")
put(n, R(1), None, "Вариант B останавливается, но на полпути: голос замирает на шаг выше главной ноты, а аккорд под ним тянет дальше. Включите сразу после него A: там этот последний шаг есть.")
n = "major-minor"
put(n, "check_answer", "The middle part, bars 19 to 26. It is in G major in both versions. In A both the home note and the mode change there. In B only the home note changes: the mode stays major.",
    "Середина, такты с 19-го по 26-й. В обоих вариантах она в соль мажоре. В варианте A там меняются и главная нота, и лад. В варианте B меняется только главная нота, а лад остаётся мажорным.")
put(n, X(0), "Of the 122 sung notes only 30 change, and each moves by one semitone, the smallest step on a piano. In the verses every G becomes G#, and every C becomes C#. The chords change to match.",
    "Из 122 спетых нот меняются только 30, и каждая сдвигается всего на полутон — это самый маленький шаг на фортепиано. В куплетах каждая соль становится соль-диезом, а каждая до — до-диезом. Вслед за ними меняются и аккорды.")
put(n, X(1), "Home does not move. In both versions the verse ends on E, over a chord built on E. Only some of the notes around it are different.",
    "Главная нота остаётся той же. В обоих вариантах куплет заканчивается на ноте ми, и аккорд под ней тоже построен на ми. Другие только некоторые ноты вокруг неё.")
put(n, X(3), "Minor and major also have something in common. The chord that pulls home, B7, is the same in both versions, and it contains D#. That note belongs to E major. Minor borrows it, because it lies just under home and wants to step up into it.",
    "Есть у минора с мажором и общее. Аккорд B7 (он же H7), который тянет домой, в обоих вариантах один и тот же, и в нём есть ре-диез. Эта нота из ми мажора. Минор берёт её взаймы: она стоит прямо под главной нотой и просится вверх, к ней.")
put(n, R(0), "A can sound cheerful: it is quick and it swings. Its verses are in minor, though. Play B again: some notes there are a semitone higher. Compare the mood once more.",
    "Вариант A и правда может звучать бодро: он быстрый, со свингом. Но куплеты в нём минорные. Включите ещё раз B: некоторые ноты там на полутон выше. Сравните настроение ещё раз.")
put(n, R(1), None, "В варианте B куплеты мажорные. Включите ещё раз A и заметьте, как те же слова звучат чуть темнее.")
n = "blue-notes"
put(n, "title", "The voice and the chord", "Голос и аккорд")
put(n, "listen_for", "The band is the same in A and B. Some of the voice's notes are different. Listen to how they sound against the chords.",
    "Ансамбль в A и B один и тот же, а некоторые ноты голоса разные. Слушайте, как они звучат вместе с аккордами.")
put(n, R(0), "In A, over the first chord, the voice sings a note just below one that the piano plays. Play B: there the voice sings the piano's note.",
    "В варианте A над первым аккордом голос поёт ноту чуть ниже той, что есть у фортепиано. Включите B: там голос поёт ту же ноту, что и фортепиано.")
put(n, R(1), "B has the chords and the form of a blues, so it is a blues too. In A the voice also rubs against the chord. Play A again and listen to “lost”.",
    "У варианта B блюзовые аккорды и форма, так что он тоже блюз. Но в варианте A голос ещё и спорит с аккордом. Включите A снова и послушайте слово «нас».")
put(n, R(2), "Each changed note moves by one semitone, the smallest step on a piano. Switch versions on “clicker”: in A the first syllable is lower and rubs against the chord.",
    "Каждая изменённая нота сдвинута всего на полутон — это самый маленький шаг на фортепиано. Переключайте варианты на слове «музее»: в варианте A ударный слог ниже и спорит с аккордом.")
put(n, X(2), "In some other styles a clash like that would sound like a mistake. In the blues it is wanted: the note rubs against the chord and gives the line its edge.",
    "В некоторых других стилях такое столкновение показалось бы ошибкой. В блюзе оно нужно: нота спорит с аккордом, и мелодия звучит острее.")
put(n, "term.meaning", "A note sung or played a little lower than the major scale has it, most often the third, the fifth or the seventh. It comes from African American music and is heard in blues, jazz, soul and rock.",
    "Нота, которую поют или играют чуть ниже, чем она стоит в мажоре; чаще всего это третья, пятая или седьмая ступень. Она пришла из афроамериканской музыки; её можно услышать в блюзе, джазе, соуле и роке.")
n = "swing"
put(n, "listening_question", "In which one do you hear a lilt: long, short, long, short?")
put(n, "choices[0]", "A has the lilt"); put(n, "choices[1]", "B has the lilt")
put(n, R(0), "In A the note between two taps comes a little after the middle. Play B: there it sits exactly in the middle.",
    "В варианте A нота между долями звучит чуть позже середины. Включите B: там она стоит ровно посередине.")
put(n, X(2), "How much longer is a matter of style and speed. Textbooks often write swing as two to one. The faster the song, the more even the two parts usually get. Here it is about three to two.",
    "Насколько длиннее — зависит от стиля и скорости. В учебниках свинг часто записывают как два к одному. Чем быстрее песня, тем обычно ровнее эти части. Здесь примерно три к двум.")
put(n, "check", None, "Включите всю песню и отбивайте доли. Переключайтесь с A на B и обратно, не переставая отбивать. Становится ли сам пульс быстрее или медленнее?")
put(n, "check_answer", "No. Both versions run at 132 beats a minute, and your taps fit both. The notes between the taps move, the taps do not.",
    "Нет. В обоих вариантах 132 удара в минуту, и ваши удары подходят к обоим. Сдвигаются ноты между долями, а не сами доли.")
put(n, "term.meaning", None, "Манера игры, при которой каждая доля делится на более длинную и более короткую части. Так играют бо́льшую часть джаза, многие блюзы и рок-н-ролл. «Свингует» говорят и об ансамбле, под который хочется двигаться.")
n = "motif"
put(n, "listen_for", "There are two lines here. The first is the same in A and B. Listen to how the second begins, on “Ten”.")
put(n, X(1), "In A every line of the verses starts with the same four notes: G, E, B, G. They come back through the whole song, so there is time to remember them.",
    "В варианте A каждая строка куплетов начинается с одних и тех же четырёх нот: соль, ми, си, соль. Они возвращаются на протяжении всей песни, и их успеваешь запомнить.")
put(n, X(2), "But the line does not repeat itself whole. The first one goes on to A, the second jumps higher, to C.",
    "Но целиком строка не повторяется. Первая идёт дальше на ля, вторая прыгает выше, на до.")
put(n, X(3), "The lines of B are not wrong. Each one fits its chords and ends well. They simply do not share a beginning. A figure that comes back is one of the things that make a tune easy to remember.",
    "В строках варианта B нет ошибок. Каждая подходит к своим аккордам и хорошо заканчивается. Просто у них нет общего начала. А фигура, которая возвращается, — одна из причин, почему мелодию легко запомнить.")
put(n, R(0), "In A the first four notes come back, and then the line goes its own way. In B the second line has other notes from the start.",
    "В варианте A первые четыре ноты возвращаются, а дальше строка идёт своим путём. В варианте B у второй строки с самого начала другие ноты.")
put(n, "labels[0]", "Verse lines start with the same figure", "Строки куплетов начинаются с одной фигуры")
put(n, "labels[1]", "Each verse line starts in its own way", "У каждой строки куплета своё начало")
put(n, "choices[0]", "The beginning comes back in A"); put(n, "choices[1]", "The beginning comes back in B")
put(n, R(2), "Hum the first four notes of the first line and keep humming them when the second line starts. In A they match the voice, in B they don't.",
    "Напойте первые четыре ноты первой строки и повторите их, когда начнётся вторая. В варианте A они совпадут с голосом, в варианте B — нет.")
put(n, "term.meaning", None, "Короткая фигура, часто всего из нескольких нот, которая возвращается и скрепляет музыку. Она может вернуться точно такой же, выше, ниже или с новым концом. Мотив, придуманный, чтобы остаться в голове, авторы песен называют хуком.")
n = "form"
put(n, "check", "Play the whole song in A. The last verse starts with words you have already heard. Where was that?",
    "Включите всю песню в варианте A. Последний куплет начинается со знакомых слов. Где они уже звучали?")
put(n, "check_answer", "At the start of the first verse, in bar 3: “Rise, museum, shine, museum”. After that the words are new.",
    "В начале первого куплета, в такте 3: «бросьте пульты, бросьте флешки». Дальше слова новые.")
put(n, "listen_for", "First you hear the end of a verse. Listen to what the tune does after it, in bar 19, from the word “Internet’s”.",
    "Сначала звучит конец куплета. Слушайте, что происходит с мелодией после него, в такте 19, со слова «связь».")
put(n, "question", None, "Куплет, припев, середина: зачем нужна каждая часть?")
put(n, R(0), "In A the tune, the chords and even the home note change. In B the words are new, but the tune is the verse's.",
    "В варианте A меняются мелодия, аккорды и даже главная нота. В варианте B слова новые, а мелодия — из куплета.")
put(n, X(2), None, "Середина нужна для контраста. В варианте A она уходит из ми минора в соль мажор, а голос поднимается на верхнее ми, самую высокую ноту всей песни. В варианте B голос до неё не поднимается.")
n = "words-tune"
put(n, "check", "Play the whole song in B. Are the words sung against their stresses in the middle part too, bars 19 to 26?",
    "Включите всю песню в варианте B. А в середине, в тактах с 19-го по 26-й, слова тоже спеты с неверными ударениями?")
put(n, "check_answer", "No. The middle part is sung as in A. Only the first half of each verse line is changed; after the short pause the words are natural again: “watch how Umka runs the show”.",
    "Нет. Середина спета так же, как в варианте A. Изменена только первая половина каждой строки куплета, а после короткой паузы слова снова звучат естественно: «всё в планшете, всё у вас».")
put(n, X(0), "The words and the band are the same. In the first half of every verse line B swaps the notes in each pair of syllables: the stressed syllable gets the note of the unstressed one, and the other way round.",
    "Слова и партия ансамбля одни и те же. Но в первой половине каждой строки куплета в варианте B ноты в каждой паре слогов поменялись местами: ударный слог получил ноту безударного, а безударный — ноту ударного.")
put(n, X(1), "In A the stressed syllable of the first “museum” starts on the beat and lasts a whole beat. In B it is squeezed in just before the beat, for less than half a beat. The syllable after it takes the beat instead and is held for more than a beat and a half.",
    "В варианте A ударный слог первого «бросьте» начинается на доле и длится целую долю. В варианте B он втиснут перед долей и длится меньше её половины. Саму долю занимает следующий, безударный слог, и тянется он больше полутора долей.")
put(n, X(3), "Music can bring out a syllable in three ways: put it on the beat, make it long, make it high. When all three pick the wrong one, the words can be harder to understand, even though every sound is there.",
    "Музыка может выделить слог по-разному: поставить его на долю, сделать долгим, сделать высоким. Когда всё это достаётся не тому слогу, слова бывает труднее разобрать, хотя все звуки на месте.")
put(n, X(4), "Moving a stress a little ahead of the beat, or behind it, is another matter. That is syncopation, and it sounds lively because the syllable stays long and strong. Here the music brings out the wrong syllable.",
    "Сдвинуть ударение чуть раньше или позже доли — другое дело. Это синкопа, и она звучит живо, потому что слог остаётся долгим и сильным. А здесь музыка выделяет не тот слог.")
put(n, "term.meaning", "In songwriting: how well the stresses of the words agree with the stresses of the music. When they agree, the words sound natural. When they don't, a word can sound strange even though every note is right.",
    "В песне — то, насколько ударения слов совпадают с ударениями музыки. Если совпадают, слова звучат естественно. Если нет, слово может звучать странно, хотя все ноты верны.")
put(n, "change_question", "Which syllables should fall on the beats in the whole song?", "Какие слоги должны попадать на доли во всей песне?")
put(n, "choices[0]", None, "Как в речи звучит A"); put(n, "choices[1]", None, "Как в речи звучит B")
put(n, R(2), "Listen only to the first half of each line, up to the short pause. In B the stresses are in the wrong places.",
    "Слушайте только первую половину каждой строки, до короткой паузы. В варианте B ударения стоят не на своих местах.")
n = "genre"
put(n, R(0), "A was meant to be rock: we asked for electric guitars and a loud drum kit. Now play B and C and compare the drums.",
    "Роком и должен был стать вариант A: мы попросили электрогитары и громкие ударные. Теперь включите B и C и сравните ударные.")
put(n, R(1), "B was meant to be pop. The two are close relatives. Compare the guitars and the drums in A.", "Вариант B задуман как поп. Эти жанры — близкие родственники. Сравните гитары и ударные в варианте A.")
put(n, R(2), "C was meant to be bossa nova, a soft Brazilian style. Play A next and compare the guitars and the drums.", "Вариант C задуман как босса-нова, это мягкий бразильский стиль. Включите следом A и сравните гитары и ударные.")
put(n, X(0), None, "Одну и ту же партию голоса мы трижды дали музыкальной нейросети. Ноты, слова и скорость были те же. Менялось только короткое описание ансамбля: рок, поп или босса-нова.")
put(n, X(2), "The second is the rhythm of the band. Rock usually stresses the second and fourth beats. Bossa nova is softer and more even, and its guitar plays shifted chords. So the same tune can sound driving or relaxed.",
    "Второе — ритм ансамбля. Рок обычно подчёркивает вторую и четвёртую доли. Босса-нова мягче и ровнее, а гитара в ней играет сдвинутые аккорды. Поэтому одна и та же мелодия может звучать и напористо, и спокойно.")
put(n, X(3), "The third is the sound of the voice: close and quiet, or loud and rough. A singer can change that without changing a note.",
    "Третье — звучание голоса: он может быть тихим и близким или громким, с хрипотцой. Для этого певцу не нужно менять ни одной ноты.")
put(n, X(4), None, "Жанр держится на привычках музыкантов и слушателей, поэтому чётких границ у него нет. Нейросеть выучила эти привычки по записям и попадает в жанр не всегда. Если какой-то из трёх вариантов вас не убедил, доверяйте своему слуху.")
