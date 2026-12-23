# Round 2: writer's responses

Lines refer to v3; fixes are in `umka_jazz_v4.ru.txt` and `jazz_ru_v4.lead`. `review-kimi.md` was still empty when this was
finished, so it is not answered. Nobody has re-read v4 yet.

| # | Finding | Answer |
|---|---|---|
| 1 | L5-6 bridge never says the show goes on (Major) | **Fixed.** «Связь оборвётся, бывает, — зал не заметит потери: видео дальше играет, гостю распахнуты двери». The offered «всё на экранах играет» was changed: «видео дальше» says it plays on, and it avoids «-нах» on a note of its own |
| 2 | L4 guest speaks, portrait answers (Major) | **Fixed.** «Встанет рядом — ждать не надо: сам начнёт рассказ портрет». Nobody speaks; standing near starts the story. The offered «словно ожил» was not used |
| 3 | L4 «наш портрет» (Major) | **Fixed**, «наш» is gone |
| 4 | L1, 3, 7 weak syllable higher than the stressed one (Major) | **Fixed**, and in every other pair of the square halves. See *Tune* |
| 5 | L2 «на нём» (Major) | **Fixed.** «Виден каждый зал сейчас», the reader's text |
| 6 | L7 «скоро, скоро ждём» (Major) | **Fixed.** «Ровно в десять ждём гостей»: the offered words in their usual order |
| 7 | L8 «утро, кофе» (Major) | **Fixed.** «Свет, экраны, всё без спешки — Умка будит весь музей!», the reader's text |
| 8 | L3 «мягкий свет» (Major) | **Fixed.** «Тёплый свет» |
| 9 | L2 «в вечной спешке» | **Fixed.** «В этой спешке» |
| 10 | L1 «всё в одном» | **Fixed, with a change.** «Всё у вас». The offered «при вас» puts the cluster «пр» on an off-beat eighth, which a hard rule forbids |
| 11 | L5-6 вечер / свечи | **Fixed.** Бывает / играет |
| 12 | L3-4 сразу / фраза | **Fixed.** Рада / надо, the same to the ear |
| 13 | L5-6 tense | **Fixed** by 1: a habit («бывает»), then the present |
| 14 | L3 the rest cuts «сразу» from «льёт» | **Fixed in the words, offered tune change rejected.** The half now ends at a real pause («витрина рада,»), so the rest falls where one breathes. Closing the gap would leave 15 syllables without a breath |
| 15 | L3-4 who is «вы» | **Fixed.** The guest stays «он»: «вошёл», «встанет». Commands go only to the staff |
| 16 | L7-8 флешки / спешки again | **Kept,** the intended reprise by the ruling; the line around it is new |

## Tune

- First answer: G Bb A C Bb C D became Bb G C A Bb A D. Second answer: C D A C Bb A G became C A D A Bb A G.
- `check_rules.py` now fails when, inside a word, the weak syllable after the stressed one is higher. The weak syllable
  before it may be higher only if the stressed one lasts at least twice as long.
- The new check fails on v3 in 12 places and on v2 in 9 (`checks/word_melody_fails_on_v3.txt`, `..._v2.txt`); v4 passes.
- What the exception lets through: the closing step A-G in «сейчас», «портрет», «музей». The stressed note is lower but
  three times as long, on a beat, and it is the landing on the home note.
- The offered swaps alone broke two things and were adjusted: C-Bb after A left the A hanging over F7
  (`the third of V7/III rises to Bb (by step)`), and «рассказ» came out with a high «рас». That try is in `drafts/draft_v4a/`.
