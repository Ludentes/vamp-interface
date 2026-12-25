"""Second review of 2026-12-25 (reviews/second/): text fixes, and A and B swapped in swing, motif and form, so that the
fitting answer is not nearly always A. Run once; a second run would swap the versions back."""
import json, re
from pathlib import Path
REPO = Path(__file__).resolve().parents[4]
D, S = REPO / "playground/public/lessons", REPO / "playground/public/songs"
L = {i: json.loads((D / f"{i}.json").read_text(encoding="utf-8")) for i in json.loads((D / "index.json").read_text())}
if L["swing"]["variants"][0] == "straight":
    raise SystemExit("already applied")

# What the new sentences say about notes, checked in both languages' songs.
for song in ("umka-jazz", "umka-jazz-en"):
    v = {x["id"]: x["melody"] for x in json.loads((S / song / "song.json").read_text(encoding="utf-8"))["variants"]}
    for bar in (10, 18, 34):
        assert [n["pitch"] % 12 for n in v["no-motif"] if n["onset_q"] < bar * 4][-3:] == [7, 6, 4], (song, bar)
    a, b = v["square"][:4], v["wrong-stress"][:4]
    assert all(abs(n["dur_q"] - 1) < .01 and n["onset_q"] % 1 < .05 for n in a), song
    for i in (0, 2):
        assert a[i]["pitch"] > a[i + 1]["pitch"] and [b[i]["pitch"], b[i + 1]["pitch"]] == [a[i + 1]["pitch"], a[i]["pitch"]]
        assert b[i]["dur_q"] < .5 and b[i + 1]["dur_q"] > 1.5
for run in ("2026-12-25-genre-scan/takes/v_", "2026-12-25-lesson-voices/takes/en_"):
    for g in ("rock", "pop", "bossa"):
        assert "dry close-mic female vocal, minimal reverb, intimate" in json.loads((REPO / f"exp_output/pipeline_runs/{run}{g}_s1.json").read_text())["caption_text"]


def put(lesson, path, en=None, ru=None):
    o = L[lesson]
    for k in path.replace("]", "").replace("[", ".").split("."):
        o = o[int(k)] if k.isdigit() else o[k]
    o = o.get("text", o)
    for k, text in (("en", en), ("ru", ru)):
        if text:
            assert o[k] != text, (lesson, path, k)
            o[k] = text


def swap(lesson):
    """The altered version becomes A, the song as written B; letters in the texts follow."""
    d = L[lesson]
    for key in ("variants", "labels", "choices"):
        d[key][0], d[key][1] = d[key][1], d[key][0]
    other = {"A": "B", "B": "A"}
    article = r"\bA\b(?! (?:verse|return|rhythm|short|way|figure|band)\b)|\bB\b"
    keep = r"A and B|A и B|from A to B|с A на B"
    def text(s):
        return re.sub(f"{keep}|{article}", lambda m: other.get(m[0], m[0]), s)
    def walk(o):
        for k, x in (o.items() if isinstance(o, dict) else enumerate(o)):
            if k in ("en", "ru") and isinstance(x, str): o[k] = text(x)
            elif isinstance(x, (dict, list)) and k not in ("term", "claims", "song"): walk(x)
    walk(d)


put("motif", "explanation[2]", "But the line does not repeat itself whole. After those four notes the first line goes on to the note la, and the second jumps higher, to the note do.")
for x in ("swing", "motif", "form"): swap(x)

put("phrase-ends", "listen_for",
    "A phrase in music is like a line of a verse. Listen to how this one ends, “every room is set to go”, and to the band as bar 10 begins. Has the music arrived, or does it want to go on?",
    "Фраза в музыке похожа на строку в стихах. Послушайте, как заканчивается эта, «каждый зал сейчас», и что играет ансамбль в начале такта 10. Музыка успокоилась или просит продолжения?")
put("phrase-ends", "choices[0].reply", None, "В варианте A голос и ансамбль приходят домой вместе. Теперь включите B и C: в варианте B домой не приходит никто, а в варианте C — только голос.")
put("phrase-ends", "choices[2].reply", "In C the voice does come home. Listen to the band as bar 10 begins: it goes somewhere else.",
    "В варианте C голос действительно приходит домой. Послушайте ансамбль в начале такта 10: он уходит в другую сторону.")
put("phrase-ends", "choices[3].reply", "The difference is at the very end of the loop. Wait for “go” and switch versions there, one after another.",
    "Разница только в самом конце отрывка. Дождитесь слова «сейчас» и переключайте варианты именно там, один за другим.")
put("phrase-ends", "explanation[0]",
    "The line is the same up to bar 10. There, in version A, the band plays the home chord, Em6. In version B it plays the dominant, B7. In version C it plays another chord, Cmaj7. In B the last sung note changes as well.",
    "До такта 10 строка во всех вариантах одинакова. В такте 10 ансамбль играет разное: в варианте A — домашний аккорд (Em6), в варианте B — доминанту (B7, он же H7), в варианте C — другой аккорд (Cmaj7). В варианте B меняется и последняя спетая нота.")
put("phrase-ends", "explanation[2]", None, "Вариант B — запятая. Ансамбль остаётся на доминанте, а голос ждёт на фа-диезе, на шаг выше главной ноты. Аккорд тянет домой, но не приводит туда, и слух ждёт следующей строки.")
put("phrase-ends", "explanation[4]",
    "Musicians call these a perfect, a half and an interrupted cadence (in the US: authentic, half and deceptive). Each version ends its other verses the same way, in bars 18 and 34. The introduction changes too, in bar 2.",
    "Музыканты называют такие окончания полным, половинным и прерванным кадансом. В каждом варианте так же заканчиваются и другие куплеты, в тактах 18 и 34. Меняется и вступление, в такте 2.")
put("phrase-ends", "term.meaning", "The last chords of a phrase, usually two. They decide how finished the phrase sounds. Cadences do for music what full stops (in the US, periods) and commas do for a text.")
put("phrase-ends", "check_answer", None, "Запятой. Середина останавливается на B7, аккорде, который тянет домой. А приходит туда музыка только в такте 27, вместе с последним куплетом.")

put("major-minor", "check", "One part of the song has the same tune and the same chords in A and B. Play the whole song and switch between them. Which part is it?",
    "В одной части песни у вариантов A и B одинаковы и мелодия, и аккорды. Включите всю песню и переключайте варианты. Какая это часть?")
put("major-minor", "choices[0].reply", "A can sound cheerful: it is quick and lively. Its verses are in minor, though. Play B again: some notes there are a semitone higher. Compare the mood once more.",
    "Вариант A и правда может звучать бодро: он быстрый и живой. Но куплеты в нём минорные. Включите ещё раз B: некоторые ноты там на полутон выше. Сравните настроение ещё раз.")
put("major-minor", "explanation[2]",
    "The third note of the key decides. Count up from home. In A: E, F#, G. That G is three semitones above E, and it makes the key minor. In B: E, F#, G#. That G# is four semitones above E, and it makes the key major.",
    "Всё решает третья ступень (нота) тональности. Отсчитайте её от дома. В варианте A: ми, фа-диез, соль. Соль на три полутона выше ми, и лад минорный. В варианте B: ми, фа-диез, соль-диез. Соль-диез на четыре полутона выше ми, и лад мажорный.")
put("major-minor", "explanation[4]",
    "Major is often called the brighter mode and minor the darker one. But “major is happy, minor is sad” is only a rule of thumb. Speed, rhythm and words count too: A is in minor, and it is hardly a sad song.",
    "Мажор часто называют светлым ладом, а минор — тёмным. Но «мажор весёлый, минор грустный» — правило очень приблизительное. Скорость, ритм и слова тоже важны: вариант A минорный, но грустной эту песню не назовёшь.")
put("major-minor", "change_question", None, "Какими должны быть куплеты во всей песне: минорными или мажорными?")

put("blue-notes", "listening_question", None, "Какой вариант, по-вашему, больше похож на блюз?")
put("blue-notes", "choices[0]", None, "A больше похож на блюз"); put("blue-notes", "choices[1]", None, "B больше похож на блюз")
put("blue-notes", "choices[1].reply",
    "B has the chords and the form of a blues, so it is a blues too. In A the voice also rubs against the chord. Play A again and listen to “one” in “not the one”.",
    "У варианта B блюзовые аккорды и форма, так что он тоже блюз. Но в варианте A голос ещё и спорит с аккордом. Включите A снова и послушайте слово «один».")
put("blue-notes", "explanation[4]", None, "Настоящие блюзовые певцы часто скользят между двумя нотами или попадают в промежуток, где у фортепиано нет клавиши. Голос в нашей песне берёт ровно нижнюю ноту, так что здесь эта идея в самом простом виде.")
put("blue-notes", "term.meaning",
    "A note sung or played a little lower than in the major scale. Most often it is the third, fifth or seventh note of the scale. It comes from African American music and is heard in blues, jazz, soul and rock.",
    "Нота, которую поют или играют чуть ниже, чем положено в мажоре; чаще всего это третья, пятая или седьмая ступень. Она пришла из афроамериканской музыки; её можно услышать в блюзе, джазе, соуле и роке.")

put("swing", "listening_question", None, "В каком варианте слышно покачивание: длинная, короткая, длинная, короткая?")
put("swing", "choices[0]", None, "Покачивание слышно в A"); put("swing", "choices[1]", None, "Покачивание слышно в B")
put("swing", "choices[2].reply",
    "At this speed the difference is about four hundredths of a second. Count “one-and two-and” evenly with the taps. In A the notes between the taps fall on your “and”, in B they come a little after it.",
    "При такой скорости разница около четырёх сотых секунды. Считайте ровно вместе с пульсом: «раз-и, два-и». В варианте A ноты между долями совпадают с вашим «и», в варианте B звучат чуть позже.")

put("motif", "explanation[2]", "But the line does not repeat itself whole. After those four notes the first line goes on to the note A, and the second jumps higher, to the note C.")
put("motif", "labels[1]", "Verse lines start with the same notes", "Строки куплетов начинаются одинаково")
put("motif", "explanation[0]", "The words, the rhythm, the chords and the band are the same. In A, 51 of the 122 sung notes are different. The first line and the middle part are left as they were. The changed notes are marked from bar 7 on.",
    "Слова, ритм, аккорды и партия ансамбля одни и те же. В варианте A изменена 51 нота из 122. Первая строка и середина остались прежними. Изменённые ноты отмечены начиная с такта 7.")
put("motif", "explanation[1]", "In B every line of the verses starts with the same four notes: G, E, B, G. They come back in every verse, so there is time to remember them.",
    "В варианте B каждая строка куплетов начинается с одних и тех же четырёх нот: соль, ми, си, соль. Они возвращаются в каждом куплете, и их успеваешь запомнить.")
put("motif", "explanation[4]", "Two things do come back in A as well: the rhythm at the start of the lines, and the last three notes of each verse, G, F#, E. A rhythm alone can be a motif too, even when the notes change.",
    "Кое-что возвращается и в варианте A: ритмический рисунок в начале строк и три последние ноты каждого куплета — соль, фа-диез, ми. Мотивом может быть и сам ритмический рисунок, даже если ноты меняются.")
put("motif", "check", "Play the whole song and switch to B. Count how many lines start with these four notes. Count the first line too.",
    "Включите всю песню и переключитесь на вариант B. Сосчитайте, сколько строк начинается с этих четырёх нот, считая самую первую.")

put("form", "explanation[1]", "A verse is a tune that comes back with new words: it carries the story on. This song has three verses: they start in bars 3, 11 and 27.",
    "Куплет — это мелодия, которая возвращается с новыми словами: он ведёт рассказ дальше. В этой песне три куплета: они начинаются в тактах 3, 11 и 27.")
put("form", "term.meaning",
    "Two verses, a contrasting middle, and the verse again. The letters name the parts: A is the verse, B is the middle. They have nothing to do with our versions A and B. Many jazz standards are built like this. The middle is also called the bridge, or the middle eight, because it often lasts eight bars, as it does here.",
    "Два куплета, контрастная середина и снова куплет. Буквы обозначают части песни: A — куплет, B — середина. С нашими вариантами A и B они не связаны. Так построены многие джазовые стандарты. Середину называют ещё бриджем; часто, как и здесь, она длится восемь тактов.")
put("form", "check", "Play the whole song. The last verse starts with words you have already heard. Where was that?",
    "Включите всю песню. Последний куплет начинается со знакомых слов. Где они уже звучали?")

put("words-tune", "title", None, "Слова и мелодия")
put("words-tune", "choices[0]", None, "В варианте A"); put("words-tune", "choices[1]", None, "В варианте B")
put("words-tune", "choices[0].reply",
    "In A the syllables you lean on when you speak fall on the beat, and the tune is higher there. In B they are short and low, and their neighbours get the beat.",
    "В варианте A слоги, на которые вы опираетесь в речи, попадают на долю, и мелодия на них выше. В варианте B они короткие и низкие, а долю получают соседние слоги.")
put("words-tune", "choices[1].reply", "Try speaking along with B, in time with the singer. You will find yourself saying “MU-se-UM”. Then do the same with A.")
put("words-tune", "explanation[0]",
    "The words and the band are the same. In the first half of every verse line B swaps the pitches in each pair of syllables. It also makes the stressed syllable short and puts it before the beat, while the unstressed one gets the beat and more time.",
    "Слова и партия ансамбля одни и те же. Но в первой половине каждой строки куплета в варианте B ноты в каждой паре слогов поменялись высотой. Кроме того, ударный слог стал коротким и попал перед долей, а безударный получил саму долю и больше времени.")
put("words-tune", "explanation[1]",
    "In A the stressed syllable of the first “museum” starts on the beat and lasts a whole beat. In B it is squeezed in just before the next beat, for less than half a beat. The syllable after it takes that beat instead and is held for more than a beat and a half.",
    "В варианте A ударный слог первого «бросьте» начинается на доле и длится целую долю. В варианте B он втиснут перед следующей долей и длится меньше половины доли. На саму эту долю попадает соседний, безударный слог, и тянется он больше полутора долей.")
put("words-tune", "explanation[3]", "Music can bring out a syllable in different ways: put it on the beat, make it long, make it high. When all of these pick the wrong one, the words can be harder to understand, even though every sound is there.")
put("words-tune", "check", "Play the whole song and switch to B. Are the words sung against their stresses in the middle part too, bars 19 to 26?",
    "Включите всю песню и переключитесь на вариант B. Неверные ударения остаются и в середине, в тактах 19–26?")

put("genre", "choices[0].reply", "A was meant to be rock: we asked a music model, a computer program, for electric guitars and a loud drum kit. Now play B and C and compare the drums.",
    "Роком и должен был стать вариант A: мы попросили у музыкальной нейросети электрогитары и громкие ударные. Теперь включите B и C и сравните ударные.")
put("genre", "explanation[0]", "We gave one singing part three times to a music model, a program that makes recordings. The notes, the words and the speed were the same. Only a short description of the band was different: rock, pop or bossa nova.")
put("genre", "explanation[1]", None, "Первое, что замечает слух, — инструменты. Для рока мы попросили электрогитары с хриплым, перегруженным звуком и громкие ударные, для попа — синтезаторы и бас-гитару, для босса-новы — гитару с нейлоновыми струнами и лёгкий шейкер (погремушку).")
put("genre", "explanation[2]", "The second is the rhythm of the band. Rock usually stresses the second and fourth beats. Bossa nova is softer and more even, and its guitar often plays chords between the beats: that is syncopation. So the same tune can sound driving or relaxed.",
    re.sub(r"Босса-нова мягче и ровнее, [^.]*\.", "Босса-нова мягче и ровнее, а гитара в ней часто берёт аккорды между долями: это синкопы.", L["genre"]["explanation"][2]["text"]["ru"]))
put("genre", "explanation[3]", "The third is the sound of the voice: close and quiet, or loud and rough. A singer can change that without changing a note. Here we asked for the same close, quiet voice all three times.",
    "Третье — звучание голоса: он может быть тихим и близким или громким, с хрипотцой. Для этого певцу не нужно менять ни одной ноты. Здесь мы все три раза просили один и тот же голос, тихий и близкий.")
put("genre", "explanation[4]", "A genre is a habit shared by players and listeners, so its borders are soft. A model has learned these habits from recordings and does not always get them right. If one of the three does not convince you, trust your ear.")
put("genre", "check_answer", "The tune, the words and the speed stay, so the line goes on as if nothing had happened. The instruments and their rhythm change, and with them the genre.",
    "Мелодия, слова и скорость остались, поэтому строка продолжается как ни в чём не бывало. Изменились инструменты и их ритм, а вместе с ними и жанр.")


def tidy(o):
    for k, x in (o.items() if isinstance(o, dict) else enumerate(o)):
        if isinstance(x, (dict, list)) and k not in ("claims", "song"): tidy(x)
        elif k == "en" and isinstance(x, str): o[k] = re.sub(r"(?<=\w)'(?=\w)", "’", x)
        elif k == "ru" and isinstance(x, str): o[k] = re.sub(r"с (\d+)-го по (\d+)-й", r"\1–\2", x)


for i, d in L.items():
    tidy(d); (D / f"{i}.json").write_text(json.dumps(d, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
