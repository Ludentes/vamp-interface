# Adversarial review: `start.json`, `words.json`, i18n strings `hood` to `token`

**Verdict.** The main result holds: with the seven heads off, the words go and the tune stays, in three songs with 8 takes each. Every number printed on the pages matches the data files. Five explanations around the result are wrong or too strong, and a hostile expert would find them. The worst is the check question.

I did not listen to the audio. What I say about sound comes from saved recogniser transcripts and measurements. Head sizes come from one take (`chiA_s6`) at the first step, using the guide's own method (`p1_removed_size.py`).

I am returning the whole report here and did not write `report.md`.

---

## A. Wrong: fix before showing

### A1. The check question and its answer are false as written
**Text (`check`):** "Suppose you switch off seven heads picked at random, and the words stay. Why does that prove little?"
**Text (`check_answer`):** "Because most heads add little, so there was not much to break. … For C we took the strongest others instead."

- **Random sevens are not weak.** Drawn from all 384 heads, a random seven has a median size of 80.6, against 81.7 for the reading seven. 47 % of draws are at least as big (`probe_random7.out`).
- **The weak picks came from layers 2–6 only.** `cover_lab.py:39` draws only there. In those layers the random median is 33.9.
- **C is not "the strongest others".** Among all 384 heads the C heads rank 18, 119, 130, 131, 138, 143 and 147. The real top seven sit in layers 7–22 and add up to 590, against 121 for C (`probe_heads.out`, `probe_random7.out`). `p1_removed_size.py` picks only from layers 2–6, and `generator.md` says "in the same layers". The page dropped that.
- **Caveat:** I did not correct for the network's state growing in later layers. So say "in the same layers" and make no claim about all heads.

**EN question:** "At first we switched off seven random heads from the same layers, and the words stayed. Why did that prove little?"
**RU question:** «Сначала мы выключили семь случайных голов из тех же слоёв, и слова остались. Почему это почти ничего не доказывало?»
**EN answer:** "Because our two random picks added 3 and 6 times less than the reading heads: there was not much to break. So for C we took the strongest others in these layers. A control has to be at least as big as the thing it is compared with."
**RU answer:** «Потому что две наши случайные семёрки вносили в 3 и в 6 раз меньше, чем читающие головы: ломаться было почти нечему. Поэтому для C мы взяли самые сильные из остальных голов в этих слоях. Контроль должен быть не слабее того, с чем его сравнивают.»

### A2. The attention sink paragraph contradicts the page's own data
**Text:** "For 289 of the 384 heads it is the favourite place in the whole text, whatever is being sung. … so a head with nothing to do parks it somewhere. … A head that reads is different: it looks at a word only while that word is sung."

- **"Whatever is being sung" is wrong.** 289 is the favourite averaged over the song (`attention_heads.py`, `mean = w.mean(1)`). Only 80 heads have it on top during every one of the 64 words, and only 50 at 90 % or more of all moments.
- **"Nothing to do" is wrong.** Six of the seven reading heads are among the 289 (all but layer 6 head 8), and so are five of the seven C heads.
- **"Only while" is too strong.** Layer 4 head 3 keeps 5.2 % on «флешки» while other words are sung, as a tap on the map shows. The reading heads find the right word 86–100 % of the time (`findings.md:28`).
- Supported: attention sums to 100 %, language models do this too, and it is called an attention sink (`citation-report.md:114-115`).

**EN:** "Do not be fooled by that stress mark. Averaged over the song, it is the favourite place in the whole text for 289 of the 384 heads, even for 6 of the 7 reading ones. Attention has to add up to 100 %, so a head that finds nothing useful still has to put it somewhere. Language models do this too, often with the first token; it is called an attention sink. You know a reading head by its movement: it turns to a word when that word is sung, and then moves on."
**RU:** «Пусть этот знак ударения вас не обманет. В среднем по песне это любимое место во всём тексте для 289 из 384 голов, даже для 6 из 7 читающих. Сумма внимания всегда равна 100 %, и если голова не нашла ничего полезного, ей всё равно нужно куда-то его деть. Так бывает и в языковых моделях, часто с первым токеном; это называют «стоком внимания» (attention sink). Читающую голову выдаёт движение: она переходит к слову, когда его поют, а потом идёт дальше.»

### A3. English 14 %: the page gives a cause its own guide contradicts
**Text:** "In the English song B keeps 14 % of the words. We chose the heads by watching the Russian song, and in English the list fits less well."

- `generator.md` says of these takes: "Its few 'right' words are mostly chance hits."
- Aligning the eight transcripts with the lyrics gives almost only "the, to, and, you, its, all" (`probe_random7.out`; my alignment is simpler than the test bench's). The transcripts are invented songs, such as "did i get so lost in your dream".
- That the list fits English less well is measured (`findings.md:38`). That this causes the 14 % is not.

**EN:** "In the English song B still scores 14 %. Those are mostly chance hits on small words such as “the” and “to”: the voice sings a text of its own. The list also fits English a little less well; we chose it on the Russian song."
**RU:** «В английской песне у B всё же 14 %. Это в основном случайные совпадения коротких слов вроде the и to: голос поёт собственный текст. К тому же для английского этот список подходит чуть хуже: мы выбрали его на русской песне.»

---

## B. Too strong, or a missing fact that an expert will ask about

### B1. The demo sings the words too, and the page never says so
**Text (`limits[0]`):** "The words of the song come in through these 7 heads. The tune comes another way: from a demo of the song, sung by another program…"

- The first expert question is "Does the demo not contain the words?" It does: DiffSinger sings «флешки» (`singer.md`), and the codes carry "a rough trace of the words" (`codes.md`). Every B take had that demo.
- This makes the result stronger, so say it.
- "Come in through" was tested only as "are needed". Nobody switched off the other 377 heads. `claims.md:14` rests on the same test.

**EN:** "Without these 7 heads the words do not get in. The tune comes another way: from a demo of the song, sung by another program, which the network gets along with the text. The demo has the words too, but in B that did not help."
**RU:** «Без этих 7 голов слова в песню не попадают. Мелодия приходит другим путём: из демозаписи, которую спела другая программа и которую нейросеть получает вместе с текстом. Слова в демозаписи тоже есть, но в B это не помогло.»

### B2. C: "add even more to the song", and what C was for
**Text:** "C is the control. There we switched off 7 other heads, and together they add even more to the song than the reading ones. The words stay."

- The numbers are 120.6 against 81.7, or 88.2 against 82.0 for the part that changes over the song (`p1.out`). They measure the network's state, not the song, at one step of one take.
- The reason for C appears only inside the folded answer at the end. The design's success test is that a visitor can say why C was needed.

**EN:** "C is the control: 7 other strong heads from the same layers are off. At the first step, where we measured it, they add even more than the reading ones. The words stay. So B did not lose them just because we broke something big."
**RU:** «C — контрольная запись: выключены 7 других сильных голов из тех же слоёв. На первом шаге, где мы это измерили, они вносят даже больше, чем читающие. Слова остались. Значит, в B они пропали не просто потому, что мы сломали что-то большое.»

### B3. The reader is not told which take is playing
**Text:** "One recording could be luck. So we made 8 of each, with different random starts…"

- The page plays seed 6 (`export_hood.py`, `SEED = 6`). Its A is the best of the 8 (0.955 against a median of 0.94; `README.md:30` says so too).
- Its B is the emptiest: the recogniser wrote only «т азей» for the whole song. Other B takes give long strings of syllables.
- A, B and C share one random start. That is the strongest point of the comparison, and the page leaves it out.
- The last column is an average over shuffles, not a median (`tune_check.py`). This is minor.

**EN:** "One recording could be luck. So we made 8 of each, from 8 random starts, and did the same for two more songs. The three above share one start; their A is the best of its 8. The tables show medians."
**RU:** «Одна запись может быть случайностью. Поэтому мы сделали по 8 записей каждого варианта, с 8 разными случайными началами, и повторили всё ещё для двух песен. У трёх записей наверху начало общее, и A среди своих восьми — лучшая. В таблицах медианы.»

### B4. The map does not say what it was measured on
**Text:** "This is an average over the 64 words of the song."

It is one take, `chiA_s6`, a close twin of A and not A itself (`generator.md:5`), at the first of the 5 steps (`full_step 0`).

**EN:** "This is an average over the 64 words of the song, measured in a near-twin of recording A at the first of the 5 steps."
**RU:** «Это среднее по 64 словам песни; измерено на почти точном двойнике записи A, на первом из 5 шагов.»

### B5. "Nothing else changes"
**Text:** "their output is set to zero, and nothing else changes" / «а больше ничего не меняли».

Everything after those heads changes. The Russian is right and the English is not.

**EN:** "their output is set to zero, and we changed nothing else." **RU:** keep.

### B6. "LoRA would work here too"
We have trained nothing. The authors do offer it (ACE-Step `README.md:45, 83`).

**EN:** "LoRA works here too: the authors offer training for it."
**RU:** «LoRA здесь тоже работает: авторы предлагают такое дообучение.»

### B7. Map legend: "White: nothing on the sung word"
The page's own list shows 0.6–1.1 % for white squares.

**EN:** "White: almost nothing on the sung word."
**RU:** «Белый: на слово, которое поётся, голова почти не смотрит.»

---

## C. The reader

### C1. The title gives the answer away
"Where do the words live?" stands above the question "What is missing in one of them?", whose first option is "The words". The start page and the lyrics in the English intro point the same way. The lyrics must stay, because an English reader needs them. Change the title before the reveal (`question`, `title`, `hoodFirst`) and use the present title as a heading after it.

**EN:** "What did we switch off?" **RU:** «Что мы выключили?»

### C2. Start page: «э» appears in a word that has no «э»
"The word is cut into 4 pieces: «фл», «э», a stress mark, «шки»." The word was just written «флешки». The reason comes only on page 1, after the map, and the map panel already shows «флэшки». An English reader also cannot read the pieces.

**EN:** "The lyrics go in separately. We write the word as «флэ́шки», so that it is sung right. It is cut into 4 pieces: «фл» (fl), «э» (e), a stress mark, «шки» (shki)."
**RU:** «Текст песни подаётся отдельно. Слово мы пишем как «флэ́шки», чтобы его правильно спели. Оно режется на 4 кусочка: «фл», «э», знак ударения, «шки».»

On page 1, move the first `after_map` paragraph above the map and add the same Latin letters.

### C3. Start page: the music tokens lead nowhere
The demo becomes codes, and then the big network "starts from noise with a little of the demo mixed in". Nothing says that the network reads the codes. It gets them at every step (`generator.md`, inputs table; `codes.md`: "the generator gets the guide twice").

**EN:** "The big network, ACE-Step 1.5, starts from noise with a little of the demo mixed in. In 5 steps it turns this into the whole song, reading the music tokens and the text as it goes."
**RU:** «Большая нейросеть, ACE-Step 1.5, начинает с шума, к которому подмешано немного демозаписи. За 5 шагов она делает из него всю песню и на каждом шаге читает музыкальные токены и текст.»

This also removes "improves the whole song 5 times", which can be read as "five times better".

### C4. "It does not write the next piece"
This opens a column, so "it" has no noun. "Piece" can also mean a piece of music.

**EN:** "The music network does not write the next token. It improves all moments of the song together, in 5 steps."
**RU:** «Музыкальная нейросеть не дописывает следующий токен, а за 5 шагов улучшает всю песню сразу.»

### C5. The planner
"We keep the planner switched off. The notes come from our composer." The planner writes tokens, not notes, so the two sentences do not connect.

**EN:** "We keep the planner switched off: our music tokens come from the demo."
**RU:** «Планировщик у нас выключен: музыкальные токены берутся из демозаписи.»

### C6. Crosses on the map
A is selected by default, so the reader sees no crosses.

**EN:** "Choose B or C above, and crosses mark the heads that are off."
**RU:** «Выберите наверху B или C, и крестики отметят выключенные головы.»

### Your questions, answered
- **After page 1, can the reader say where the words enter?** Yes.
- **Can they say what C was for?** Only if they open the last answer. B2 fixes that.
- **Can an English reader hear that the words are missing in B?** Probably, thanks to the transliteration and the hint at 0:04. The B excerpt is also the least word-like of the eight. Only a real listener can confirm it.
- **Does anything give the answer away?** Yes, the title (C1).

---

## D. Language

| Where | Now | Problem | Replace with |
|---|---|---|---|
| EN `notesRight`, `numbers[1]` | "Notes on the tune" | reads as "remarks about the tune" | "Right notes" (matches «Верные ноты») |
| EN `numbers[1]` | "within half a semitone, the smallest step on a piano, of the written ones" | sounds as if half a semitone were the smallest step | "within half a semitone of the written ones (a semitone is the smallest step on a piano)" |
| EN `theWay`, `backToWay` | "The way of the word" | not idiomatic | "The path of the word", "Back to the path of the word" |
| EN `tryYourself` | "Check yourself" | calque | "Test yourself" |
| EN start, codes | "each one of 64,000" | trips the reader | "each one of 64,000 possible values" |
| EN/RU `different[1]` | "word table" / «таблица слов» | the table holds tokens, and this reader knows embeddings | "embedding table" / «таблица эмбеддингов» |
| RU start, notes | «ставит слово на две ноты» | wrong collocation | «кладёт слово на две ноты» |
| RU `after_map[0]` | «чтобы оно правильно спелось» | unnatural | «чтобы его правильно спели» |
| RU `numbers[0]` | «записей каждого вида» | the glossary term is «вариант» | «каждого варианта» (in B3) |
| RU `llm` | «а здесь — вбок, от звука к словам» | calque of "across" | «а здесь — в другую последовательность, от звука к словам» |
| RU `map[1]` | «посмотрите, куда смотрит голова» | the same verb twice | «Нажмите на квадрат, и увидите, куда смотрит голова…» |

**Do the two languages state the same facts?** Yes, with two exceptions: B5, and the octave (G4 and F#4 against «соль и фа-диез»), which is harmless. The empty Russian lyrics paragraph is a fair difference.

---

## E. Truth table for the remaining sentences

| Statement | Rating | Evidence |
|---|---|---|
| Two notes by rule; 5 codes a second; 64,000; 4 pieces; 1640 × 64; 48,000 | supported | `start.data.json`, `codes.md`, `words.md` |
| "A small singing network" | supported, relative to ACE | 128 M against 1.6 billion numbers, `README.md:15` |
| "Improves all moments together, 5 times" | supported; wording in C3 and C4 | `generator.md`, "all 820 sound tokens exist from the start" |
| The lyrics take only the table from Qwen3, then ACE's own encoder | supported | `words.md:63-65` |
| The style description passes through Qwen3 | supported; it is the embedding version | `words.md:39, 84` |
| The planner is a language model that writes music tokens | supported | `codes.md` |
| 384 such heads | supported; cross-attention only, and "such" covers it | `generator.md` |
| Tune 88 / 87 %; words 94 / 0 / 90 % | supported | `heads_off/results/tune.json`, `table.md` |
| The rhythm is as close as before | supported | onset F1 0.70 and 0.71 (p .69), `table.md` |
| Clicks 6.5 against 1 | supported | `table.md`, p .01 |
| "0 % is not silence" | supported | the B transcripts of the main recogniser |
| The authors use the same 7 heads to check recordings against lyrics | supported | `lyric_alignment_common.py`, `_DEFAULT_LAYERS_CONFIG`; `dit_score.py` |
| "We found them without that list" | our own word only | `findings.md:29`; the script itself contains the list, so an outsider cannot check it |
| "We chose the heads by watching the Russian song" | supported | `findings.md:27`; the other two songs were measured at the third step |
| "Most heads add little" | wrong as a general claim | A1 |
| Language models: ablation, same formula, looks back at the text so far | supported for GPT-type models | `generator.md` |

---

## F. The guide has the same slips
- `findings.md:33` says "the seven strongest other heads in layers 3, 5 and 6". They were chosen from layers 2–6.
- `generator.md` says "For 289 of the 384 it is the same one" without "on average", and does not mention that six reading heads are among them.

## Order of work
A1, A2, A3, then B1, B2, C1, C2, C3, then the rest. New numbers in the texts (6 of 7; 8 random starts) need a place in the data file for the claims test.

## Files written
All in `/home/newub/w/vamp-interface/exp_output/pipeline_runs/2026-12-25-under-the-hood/reviews/content/`:
- `progress.md`
- `probe_heads.py`, `probe_heads.out`: who the 289 are, and the size of all 384 heads
- `probe_random7.py`, `probe_random7.out`: random sevens from all layers, and chance hits in the English B
