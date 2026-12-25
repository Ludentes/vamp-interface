import json
from pathlib import Path
OUT=Path('playground/public/hood')
import re
glue=lambda x: re.sub(r"(?<=\d) (?=\d{3}|%)","\u00a0",x)
def T(en,ru,*claims):
    en,ru=glue(en),glue(ru)
    d={"en":en,"ru":ru}
    if claims: d["claims"]=[{"from":a,"value":b} for a,b in claims]
    return d
TOTAL=("heads.total",384); OFF=("heads.off_count",7)
jazz="songs[0]"
words={
"title":T("Where do the words live?","Где живут слова?"),
"question":T("Where do the words live?","Где живут слова?"),
"intro":[
 T("One neural network, ACE-Step 1.5, sings this song and plays all the instruments. Here are the first two lines, three times. In two of the three we changed something inside the network.",
   "Эту песню поёт и играет одна нейросеть, ACE-Step 1.5. Здесь трижды звучат две первые строчки. В двух записях из трёх мы кое-что изменили внутри нейросети."),
 T("The song is in Russian. Its words are: “Bróste púlty, bróste fléshki, vsyo v planshéte, vsyo u vas; khvátit bégat v étoy spéshke, víden kázhdy zal seychás.” They mean: drop the remotes, drop the flash drives, it is all in the tablet, it is all yours; enough running around in a hurry, you can see every room now.",
   "")],
"listening_question":T("What is missing in one of them?","Чего не хватает в одной из записей?"),
"choices":[
 {**T("The words","Не хватает слов"),"reply":T("Yes. In B the words are gone.","Да. В записи B слов песни больше нет.")},
 {**T("The tune","Не хватает мелодии"),"reply":T("By our measure the tune is still there: 87 % of the sung notes in B are the written ones, against 88 % in A. What has gone is the words.",
    "По нашим измерениям мелодия на месте: в B верны 87 % спетых нот, а в A 88 %. Пропали слова.",(jazz+".tune.A",88),(jazz+".tune.B",87))},
 {**T("The rhythm","Не хватает ритма"),"reply":T("By our measure the rhythm is as close to the written one as before. What has gone is the words.","По нашим измерениям ритм так же близок к записанному в нотах, как и раньше. Пропали слова.")},
 {**T("I hear no difference","Разницы не слышу"),"reply":T("Play the first line again and switch from A to B. At 0:04 A sings “fleshki” («флешки»). B sings something else there.",
    "Включите первую строчку ещё раз и переключитесь с A на B. На 0:04 в записи A поётся «флешки», а в B — что-то другое.",("versions[0].id","A"))}],
"labels":[T("the network as it is","нейросеть как есть"),T("seven reading heads off","выключены семь читающих голов"),T("seven other strong heads off","выключены семь других сильных голов")],
"reveal":[
 T("An attention head is a small search engine inside the network. The ones we mean look from the sound to the text: for every moment of the song, a head spreads its attention over the pieces of the lyrics and brings back a mix of them. This network has 384 such heads.",
   "«Голова» внимания — это маленькая поисковая машина внутри нейросети. Те, о которых речь, смотрят от звука к тексту: для каждого мгновения песни голова распределяет внимание по кусочкам слов и приносит их смесь. Таких голов в этой нейросети 384.",TOTAL),
 T("In B we switched off 7 of them: their output is set to zero, and nothing else changes. The voice still sings our tune, but not our words.",
   "В записи B мы выключили 7 из них: вместо их ответа подставили нули, а больше ничего не меняли. Голос по-прежнему поёт нашу мелодию, но не наши слова.",OFF),
 T("C is the control. There we switched off 7 other heads, and together they add even more to the song than the reading ones. The words stay.",
   "C — контрольная запись. В ней выключены 7 других голов, и вместе они вносят в песню даже больше, чем читающие. Слова остались.",OFF)],
"numbers":[
 T("One recording could be luck. So we made 8 of each, with different random starts, and did the same for two more songs. The numbers are medians.",
   "Одна запись может быть случайностью. Поэтому мы сделали по 8 записей каждого вида, с разным случайным началом, и повторили всё ещё для двух песен. В таблицах медианы.",(jazz+".takes",8)),
 T("Words heard: the share of our words that a speech recogniser wrote down. Notes on the tune: the share of sung notes that lie within half a semitone, the smallest step on a piano, of the written ones.",
   "Услышанные слова: доля наших слов, которые записала программа распознавания речи. Верные ноты: доля спетых нот, которые отличаются от написанных не больше чем на половину полутона, самого маленького шага на фортепиано."),
 T("The last column compares B with our notes in shuffled order. That is what a wrong tune would score: 17 % in this song.",
   "В последнем столбце B сравнивается с нашими нотами, перемешанными в случайном порядке. Столько набрала бы чужая мелодия: в этой песне 17 %.",(jazz+".shuffled",17))],
"map":[
 T("Every square is one head: 24 layers from top to bottom, 16 heads in each. The darker the square, the more of the head's attention lies on the word being sung. This is an average over the 64 words of the song. Crosses mark the heads that are off in the version you have chosen above.",
   "Каждый квадрат — одна голова: 24 слоя сверху вниз, по 16 голов в каждом. Чем темнее квадрат, тем больше внимания голова отдаёт слову, которое сейчас поётся. Это среднее по 64 словам песни. Крестиками отмечены головы, выключенные в варианте, который выбран наверху.",("heads.layers",24),("heads.per_layer",16),("heads.sung_words",64)),
 T("Tap a square to see what the head looks at while «флешки» (“fleshki”, flash drives) is sung.",
   "Нажмите на квадрат и посмотрите, куда смотрит голова, пока поётся слово «флешки».")],
"after_map":[
 T("The network reads the word as four pieces: «фл», «э», a stress mark and «шки». We spell it with «э» and mark the stress so that it is sung the right way.",
   "Слово нейросеть читает как четыре кусочка: «фл», «э», знак ударения и «шки». Мы пишем его через «э» и со знаком ударения, чтобы оно правильно спелось."),
 T("Do not be fooled by that stress mark. For 289 of the 384 heads it is the favourite place in the whole text, whatever is being sung. Attention has to add up to 100 %, so a head with nothing to do parks it somewhere. Language models do this too, often with the first token; it is called an attention sink. A head that reads is different: it looks at a word only while that word is sung.",
   "Пусть этот знак ударения вас не обманет. Для 289 из 384 голов это любимое место во всём тексте, что бы ни пелось. Сумма внимания всегда равна 100 %, и голова, которой нечего делать, оставляет его где-нибудь. Так бывает и в языковых моделях, часто с первым токеном; это называют «стоком внимания» (attention sink). Читающая голова ведёт себя иначе: она смотрит на слово, только пока оно поётся.",("heads.stare.heads",289),TOTAL)],
"limits":[
 T("The words of the song come in through these 7 heads. The tune comes another way: from a demo of the song, sung by another program, which the network gets along with the text.",
   "Слова песни входят через эти 7 голов. Мелодия приходит другим путём: из демозаписи, которую спела другая программа и которую нейросеть получает вместе с текстом.",OFF),
 T("This does not show that the 7 do nothing else. B also has more clicks in the sound: 6.5 in a song, against 1 in A.",
   "Это не значит, что эти 7 голов больше ничего не делают. В B к тому же больше щелчков: 6,5 на песню против 1 в A.",OFF,("clicks.B",6.5),("clicks.A",1)),
 T("0 % is not silence. The voice in B sings syllables or words of its own, just not ours.",
   "0 % — это не тишина. Голос в B поёт слоги или собственные слова, просто не наши.",(jazz+".words.B",0)),
 T("In the English song B keeps 14 % of the words. We chose the heads by watching the Russian song, and in English the list fits less well.",
   "В английской песне в B остаётся 14 % слов. Головы мы выбрали, наблюдая за русской песней, и для английской этот список подходит хуже.",("songs[2].words.B",14)),
 T("The authors of the network point to the same 7 heads: their own program uses them to check whether a recording follows its lyrics. We found them without that list.",
   "Авторы нейросети указывают на те же 7 голов: по ним их собственная программа проверяет, совпадает ли запись с текстом. Мы нашли их без этого списка.",OFF)],
"llm":T("In a language model the same test is called ablation: switch a part off and see what breaks. The formula of a head is the same too. The difference is where it looks: there, back at the text so far; here, across, from the sound to the words (cross-attention).",
   "В языковых моделях такой опыт называют абляцией: выключить часть и посмотреть, что сломается. Формула у головы та же. Разница в том, куда она смотрит: там — назад, на уже написанный текст, а здесь — вбок, от звука к словам (cross-attention)."),
"check":T("Suppose you switch off seven heads picked at random, and the words stay. Why does that prove little?",
   "Допустим, вы выключили семь случайных голов, и слова остались. Почему это почти ничего не доказывает?"),
"check_answer":T("Because most heads add little, so there was not much to break. That was our own first mistake: our two random picks added 3 and 6 times less than the reading heads. For C we took the strongest others instead. A control has to be at least as big as the thing it is compared with.",
   "Потому что большинство голов вносит мало, и ломаться было почти нечему. Мы сами сначала так ошиблись: две наши случайные семёрки вносили в 3 и в 6 раз меньше, чем читающие головы. Поэтому для C мы взяли самые сильные из остальных. Контроль должен быть не слабее того, с чем его сравнивают.",("strength.times_less[0]",3),("strength.times_less[1]",6)),
}
start={
"title":T("Under the hood","Под капотом"),
"question":T("One word on its way through the networks","Одно слово на пути через нейросети"),
"intro":[
 T("For people who know roughly how a language model works and wonder what changes when the result is a song. No music theory needed.",
   "Для тех, кто примерно знает, как устроена языковая модель, и хочет понять, что меняется, когда на выходе песня. Теория музыки не нужна."),
 T("This recording was made by our program and several neural networks. At 0:04 the voice sings «флешки» (“fleshki”, flash drives). We follow that word.",
   "Эту запись сделали наша программа и несколько нейросетей. На 0:04 голос поёт слово «флешки». За ним мы и пойдём.",("word_s[0]",4.11))],
"path":[
 {"title":T("Two notes","Две ноты"),"text":T("Our composer puts the word on two notes, G4 and F#4. It works by rules; no network decides here.","Наша программа-композитор ставит слово на две ноты, соль и фа-диез. Она работает по правилам, нейросети здесь нет.",("pitches[0]",67),("pitches[1]",66))},
 {"title":T("A demo","Демозапись"),"text":T("A small singing network (DiffSinger) sings the notes, and our program adds a simple band. This demo shows the big network the tune.","Небольшая нейросеть-певица (DiffSinger) поёт эти ноты, а наша программа добавляет простой ансамбль. По этой демозаписи большая нейросеть узнаёт мелодию.")},
 {"title":T("Music tokens","Музыкальные токены"),"text":T("The demo is squeezed into 5 codes a second, each one of 64,000. They keep the gist and lose the detail.","Демозапись сжимается до 5 кодов в секунду, и каждый — один из 64 000. Суть остаётся, подробности теряются.",("codes_per_s",5),("vocabulary",64000))},
 {"title":T("Text tokens","Токены текста"),"text":T("The lyrics go in separately. The word is cut into 4 pieces: «фл», «э», a stress mark, «шки».","Текст песни подаётся отдельно. Слово режется на 4 кусочка: «фл», «э», знак ударения, «шки».",("piece_count",4))},
 {"title":T("From noise to song","Из шума — песня"),"page":"words","text":T("The big network, ACE-Step 1.5, starts from noise with a little of the demo mixed in and improves the whole song 5 times. Here the text meets the sound.","Большая нейросеть, ACE-Step 1.5, начинает с шума, к которому подмешано немного демозаписи, и 5 раз улучшает всю песню целиком. Здесь текст встречается со звуком.",("steps",5))},
 {"title":T("Sound","Звук"),"text":T("The result is a table of 1640 moments with 64 numbers each. A last network turns it into sound: 48,000 samples a second for each ear.","Получается таблица: 1640 мгновений по 64 числа. Последняя нейросеть превращает её в звук: 48 000 отсчётов в секунду для каждого уха.",("state[0]",1640),("state[1]",64),("samples_per_s",48000))}],
"shared":[T("Tokens, embeddings, attention, softmax, residual connections. LoRA would work here too.","Токены, эмбеддинги, внимание, softmax, остаточные связи. LoRA здесь тоже применима."),
 T("The description of the style (“swing, walking bass…”) passes through a language model, Qwen3.","Описание стиля («свинг, шагающий бас…») проходит через языковую модель Qwen3."),
 T("The music network has a planner, and that is a language model: it writes music tokens one after another.","У музыкальной нейросети есть планировщик, и это языковая модель: она пишет музыкальные токены один за другим.")],
"different":[T("It does not write the next piece. It improves all moments of the song together, 5 times.","Она не дописывает следующий кусочек, а 5 раз улучшает все мгновения песни сразу.",("steps",5)),
 T("The lyrics take only the word table from Qwen3. After that they go through an encoder of the music network's own.","Для текста песни от Qwen3 берётся только таблица слов. Дальше его читает собственный кодировщик музыкальной нейросети."),
 T("We keep the planner switched off. The notes come from our composer.","Планировщик у нас выключен. Ноты пишет наша программа-композитор.")],
}
for n,d in(("words",words),("start",start)): (OUT/f"{n}.json").write_text(json.dumps(d,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
