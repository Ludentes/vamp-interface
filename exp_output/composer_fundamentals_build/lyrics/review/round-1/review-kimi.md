## Findings

### `data/song_spec/lyrics/umka_blues.ru.txt`

| line # | quote | severity | checklist item | why | replacement |
|---|---|---|---|---|---|
| 7 | `вс+ё в од-н+ом план-ш+ет` | **Blocker** | Language | After «в одном», the prepositional case requires «планшете». «В одном планшет» is broken Russian, not an acceptable poetic shortening. | `Св+ет, кл+и-мат, ки-+о-ски — +Ум-ка, о-д+ин план-ш+ет.` |
| 13–14 | `Ки-+оск за-мер-з+а-ет` | **Blocker** | Language | «Замерзает» means “is freezing / getting cold”; a nonresponsive kiosk «зависает». The correction fits the same four syllables and stress. Both repeated lines need it. | `Ки-+оск за-ви-с+а-ет — я в+и-жу ср+а-зу,` |
| 13, 15 | `ср+а-зу` / `пл+а-ну` | **Major** | Rhyme and form | «Сразу/плану» supplies only shared vowels; the post-stress material is «-азу» versus «-ану». It is noticeably weaker than the exact «нет/планшет» and «гудят/летят» rhymes in the other AAB stanzas. | Line 15: `Св+я-зи н+ет — но ф+ильм не вст+а-нет ни р+а-зу.` |
| 5–15 | No sung line contains «Умка» | **Major** | Hook | The name occurs only in the comment/title, which is not sung. There is therefore no memorable product-identifying hook. | Replace line 7 with: `Св+ет, кл+и-мат, ки-+о-ски — +Ум-ка, о-д+ин план-ш+ет.` |

### `data/song_spec/lyrics/umka_jazz.ru.txt`

| line # | quote | severity | checklist item | why | replacement |
|---|---|---|---|---|---|
| 5–6 | `ла-д+онь` / `в з+ал` | **Major** | Rhyme and form | The first A section has no rhyme. «Вдогонь» rhymes with «ладонь» and preserves the image of light following the guide. | Line 6: `Св+ет и-д+ёт за г+и-дом вдо-г+онь.` |
| 8–9 | `м+ол-ча` / `пор-тр+ет` | **Major** | Rhyme and form | The second A section also has no rhyme. The replacement supplies «привет/портрет» and restores the showcase’s greeting from the product scenario. | Line 8: `Г+ость и-д+ёт к ви-тр+и-не — при-в+ет,` |
| 14–15 | `за-мр+ёт` / `р+ад` | **Major** | Rhyme and form | The returning A section again fails to rhyme. «Замрёт/умрёт» gives the required rhyme without changing either line’s seven-syllable shape. | Line 15: `Г+ость мол-ч+ит — и ш+ум у-мр+ёт.` |
| 15 | `он сл+у-шать р+ад` | **Blocker** | Language | «Он слушать рад» is conspicuously forced inversion for the rhyme; neutral Russian is «он рад слушать» or «ему нравится слушать». The replacement removes the construction and fixes the A-section rhyme simultaneously. | `Г+ость мол-ч+ит — и ш+ум у-мр+ёт.` |
| 5–15 | No sung line contains «Умка» | **Major** | Hook | There is no product-naming hook in the sung text. This replacement retains the guide-step scenario as a compact cause-and-effect hook. | Replace line 14 with: `+Ум-ка — ш+аг, и зв+ук за-мр+ёт,` |

### `data/song_spec/lyrics/umka_modal.ru.txt`

| line # | quote | severity | checklist item | why | replacement |
|---|---|---|---|---|---|
| 6 | `К+аж-дый шл+ёт, что +он жи-в+ой` | **Blocker** | Language; Meaning | «Каждый» has no referent in the lyrics: each person, hall, kiosk, or screen? «Шлёт, что…» is also a forced substitute for the native «сообщает». The replacement identifies the screens and preserves all seven syllables and stresses 1–3–7. | `К+аж-дый э-кр+ан: «Я жи-в+ой».` |
| 5–13 | No repeated refrain or weighted phrase | **Major** | Genre idiom | Two entirely different four-line choruses, with only isolated words such as «утром» and «ролик» recurring, do not produce the mantra-like repetition expected of modal soul-jazz. | Make lines 8 and 13 the same chorus-ending refrain: `+Ум-ка +у-тром вс+ё вклю-ч+ит.` |
| 5–13 | No sung line contains «Умка» | **Major** | Hook | The product is never named, and no line functions as a memorable refrain. The proposed repeated line fixes both failures while retaining the morning scenario. | Lines 8 and 13: `+Ум-ка +у-тром вс+ё вклю-ч+ит.` |

## Per-checklist notes

Only checks without an additional finding are listed below. The cringe failures are already identified above: broken Russian in blues lines 7 and 13–14, forced wording in jazz line 15, and the machine-translated sound of modal line 6.

### Blues

- **Meaning:** Apart from the incorrect word for a crashed kiosk, the one-tablet, admin-panel, monitoring, and offline-playback claims match the product brief without adding capabilities.
- **Singability:** The ten-to-twelve-syllable lines fit four shuffle bars without cramming, and no additional consonant cluster or line ending is unsingable.
- **Genre idiom:** The repeated complaints and resolving B lines provide the required blues turn, with first-person experience explicitly present in lines 9 and 13.
- **Rules:** There are no named people, prohibited technical terms, company details, or quotations.

### Jazz standard

- **Meaning:** The tablet, responsive light, portrait scenario, guide-triggered muting, offline continuation, and later content arrival all agree with the brief.
- **Singability:** Seven-to-nine syllables per four-bar swing phrase leave adequate space, and the consonant groups are manageable at the stated feel.
- **Genre idiom:** The guide’s tour is conversational, while the bridge changes perspective to the network failure and the final A returns to the tour.
- **Rules:** The sung text contains no named people, prohibited jargon, company details, or borrowed copy.

### Modal soul-jazz

- **Rhyme and form:** The eight lines form the required two four-line choruses, and this form does not impose an additional rhyme scheme.
- **Singability:** Seven-to-eight-syllable phrases have ample room over four bars, with no additional pile-up or cramped line ending.
- **Rules:** No named people, prohibited jargon, company details, or quotations occur in the sung lines.

## Verdict

- **Blues: not ready.** The single biggest problem is the broken Russian case in line 7, «в одном планшет».
- **Jazz standard: not ready.** The single biggest problem is that none of the three A sections supplies the rhyme required by the AABA lyric form.
- **Modal soul-jazz: not ready.** The single biggest problem is the absence of a sung Umka hook or recurring mantra, leaving the choruses without either product identity or the defining genre refrain.
