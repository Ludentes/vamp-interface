## jazz: exact per-word keep and loss decomposition (40 words, 44 tokens)

| line | word | guide GigaAM | guide Whisper | cover GigaAM rate | cover Whisper rate | dur s | pos | n_syl |
|---|---|---|---|---|---|---|---|---|
| 1 | мы | 1.0 | 1.0 | 0.75 | 0.75 | 0.20 | first | 1 |
| 1 | входим | 0.0 | 0.0 | 0.50 | 0.50 | 1.50 | mid | 2 |
| 1 | в зал | 0.5 | 0.0 | 0.62 | 0.25 | 1.80 | mid | 1 |
| 1 | а | 0.0 | 0.0 | 0.00 | 0.12 | 0.20 | mid | 1 |
| 1 | гид | 0.0 | 0.0 | 0.00 | 0.25 | 1.80 | mid | 1 |
| 1 | с планшетом | 1.0 | 1.0 | 0.81 | 0.81 | 2.20 | last | 3 |
| 2 | и | 1.0 | 1.0 | 1.00 | 1.00 | 0.20 | first | 1 |
| 2 | каждый | 1.0 | 1.0 | 1.00 | 1.00 | 1.50 | mid | 2 |
| 2 | зал | 1.0 | 1.0 | 1.00 | 1.00 | 1.80 | mid | 1 |
| 2 | встречает | 0.0 | 0.0 | 0.75 | 0.75 | 2.20 | mid | 3 |
| 2 | светом | 0.0 | 1.0 | 0.88 | 0.50 | 2.00 | last | 2 |
| 3 | идет | 1.0 | 1.0 | 1.00 | 0.50 | 1.50 | first | 2 |
| 3 | к витрине | 1.0 | 1.0 | 0.81 | 0.44 | 2.20 | mid | 3 |
| 3 | гость | 1.0 | 1.0 | 1.00 | 0.38 | 1.80 | mid | 1 |
| 3 | несмело | 0.0 | 1.0 | 0.38 | 0.50 | 2.20 | last | 3 |
| 4 | а | 0.0 | 0.0 | 0.50 | 0.75 | 0.20 | first | 1 |
| 4 | свет | 0.0 | 0.0 | 0.50 | 1.00 | 1.30 | mid | 1 |
| 4 | находит | 1.0 | 1.0 | 0.88 | 0.75 | 2.20 | mid | 3 |
| 4 | гостя | 0.0 | 0.0 | 0.88 | 0.12 | 2.00 | mid | 2 |
| 4 | смело | 0.0 | 1.0 | 1.00 | 1.00 | 2.00 | last | 2 |
| 5 | пропала | 0.0 | 1.0 | 1.00 | 0.75 | 1.20 | first | 3 |
| 5 | связь | 1.0 | 1.0 | 1.00 | 0.75 | 0.50 | mid | 1 |
| 5 | киоски | 1.0 | 1.0 | 0.75 | 0.75 | 1.70 | mid | 3 |
| 5 | не | 1.0 | 1.0 | 1.00 | 0.75 | 1.00 | mid | 1 |
| 5 | молчат | 1.0 | 1.0 | 0.75 | 0.50 | 2.70 | last | 2 |
| 6 | показывают | 0.0 | 0.0 | 0.38 | 0.62 | 1.70 | first | 5 |
| 6 | то | 1.0 | 0.0 | 1.00 | 0.88 | 0.20 | mid | 1 |
| 6 | что | 1.0 | 0.0 | 1.00 | 0.88 | 0.80 | mid | 1 |
| 6 | хранят | 1.0 | 0.0 | 0.50 | 0.75 | 4.70 | last | 2 |
| 7 | а | 0.0 | 0.0 | 0.75 | 0.75 | 0.20 | first | 1 |
| 7 | в зале | 0.0 | 0.0 | 0.62 | 1.00 | 1.50 | mid | 2 |
| 7 | шаг | 1.0 | 0.0 | 0.00 | 0.12 | 1.80 | mid | 1 |
| 7 | и | 1.0 | 0.0 | 0.00 | 0.12 | 0.20 | mid | 1 |
| 7 | звук | 1.0 | 0.0 | 1.00 | 1.00 | 1.80 | mid | 1 |
| 7 | стихает | 1.0 | 0.0 | 0.88 | 1.00 | 2.20 | last | 3 |
| 8 | а | 1.0 | 1.0 | 0.75 | 1.00 | 0.20 | first | 1 |
| 8 | умка | 0.0 | 0.0 | 0.12 | 0.50 | 1.50 | mid | 2 |
| 8 | весь | 1.0 | 1.0 | 0.50 | 0.88 | 1.80 | mid | 1 |
| 8 | музей | 1.0 | 1.0 | 1.00 | 1.00 | 2.00 | mid | 2 |
| 8 | включает | 1.0 | 1.0 | 1.00 | 1.00 | 2.20 | last | 3 |

exact windowed recall: guide GigaAM 0.614, guide Whisper 0.523; covers GigaAM (mean over seeds) 0.707, Whisper 0.679

### Loss decomposition for the covers (GigaAM, exact), share of all tokens

| class | tokens | share of lyric | cover keep rate in class | lost share of lyric |
|---|---|---|---|---|
| guide-clear (either ASR has it) | 32 | 0.73 | 0.80 | 0.148 |
| guide-unclear (neither ASR has it) | 12 | 0.27 | 0.47 | 0.145 |

### by line group (GigaAM exact cover keep rate vs guide-clear share)

| lines | tokens | guide GigaAM | guide Whisper | cover GigaAM | cover Whisper |
|---|---|---|---|---|---|
| 1 | 8 | 0.50 | 0.38 | 0.52 | 0.47 |
| 2 | 5 | 0.60 | 0.80 | 0.93 | 0.85 |
| 3 | 5 | 0.80 | 1.00 | 0.80 | 0.45 |
| 4 | 5 | 0.20 | 0.40 | 0.75 | 0.72 |
| 5 | 5 | 0.80 | 1.00 | 0.90 | 0.70 |
| 6 | 4 | 0.75 | 0.00 | 0.72 | 0.78 |
| 7 | 7 | 0.57 | 0.00 | 0.55 | 0.71 |
| 8 | 5 | 0.80 | 0.80 | 0.68 | 0.88 |

### lost-by-ACE words: guide clear (either ASR) but cover rate (GigaAM) < 0.5

- line 3 'несмело' dur 2.20s pos last cover rate 0.38 (Whisper 0.50)
- line 7 'шаг' dur 1.80s pos mid cover rate 0.00 (Whisper 0.12)
- line 7 'и' dur 0.20s pos mid cover rate 0.00 (Whisper 0.12)

### lost-in-guide words: neither guide ASR has it

- line 1 'входим' dur 1.50s pos mid n_syl 2 cover rate 0.50
- line 1 'а' dur 0.20s pos mid n_syl 1 cover rate 0.00
- line 1 'гид' dur 1.80s pos mid n_syl 1 cover rate 0.00
- line 2 'встречает' dur 2.20s pos mid n_syl 3 cover rate 0.75
- line 4 'а' dur 0.20s pos first n_syl 1 cover rate 0.50
- line 4 'свет' dur 1.30s pos mid n_syl 1 cover rate 0.50
- line 4 'гостя' dur 2.00s pos mid n_syl 2 cover rate 0.88
- line 6 'показывают' dur 1.70s pos first n_syl 5 cover rate 0.38
- line 7 'а' dur 0.20s pos first n_syl 1 cover rate 0.75
- line 7 'в зале' dur 1.50s pos mid n_syl 2 cover rate 0.62
- line 8 'умка' dur 1.50s pos mid n_syl 2 cover rate 0.12
