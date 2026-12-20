# Umka lyrics v3: new text from scratch (EN + RU, versions A and B)

Written 2026-12-20 by a lyrics subagent. Old lyrics (`data/song_spec/lyrics/umka*.txt`, v1/v2) were not reused or
translated. Sources read: composing handbook (Stage 4, prosody), `_topics/music-generation.md`, Pattison pages already
saved in `docs/research/sources/2026-12-20-lyric-melody-prior-art/` (perfect-match, setting-words-to-music,
structure-creates-expectations, productive-repetition), new saves in `docs/research/sources/2026-12-21-lyrics-craft/`
(Pattison *Developing Verse Ideas*, Wikipedia *Hook (music)*, *Song structure*, ru.wiki *Силлабо-тоническое
стихосложение*, *Пеон*, ru.wiktionary *утро*, *дверь*; three Pattison pages 404, logged), and the product site text
saved by the coordinator (`text/umka-site.txt`).

## Rules applied (checklist)

- Story arc, concrete images, hook naming Umka in the spotlight (first and last line of the chorus; Pattison: "title
  first, title last"); the hook should change colour as the verses move (Pattison, *Time to Let Go*).
- Verse-specific, chorus-general; chorus identical on repeats, last chorus may change its last line.
- One foot per section; every dictionary stress on a strong position; pyrrhics (a weak word on a strong position) allowed,
  a stressed syllable on a weak position not.
- Singable at 66 bpm: 7-9 syllables per line, open vowels on held line ends where possible, no «вств»/«здн» on long
  notes, short common words in Russian.
- No people, no component or product names (Sentinel, Player, MQTT, CMS, SDK, bridges, Standard, Cloud), no UI jargon
  (экспонат, локация, объект); a word or two of plain tech flavour at most (A: "update", "line"; B: "tablet").
- Images from the product site: one touch wakes a hall, a tablet, the guide and the light following, a visitor and a
  portrait lighting up, content arriving without anyone walking the halls, the show going on when the internet drops,
  a heartbeat "I'm alive", a gentle joke about an alarm that won't stop.

## Concepts

**A, "Umka, I'm here" / «Умка, я здесь» (main pick).** Point of view: one screen in a museum, speaking to Umka.
Night: the doors lock and the halls go dark, but a screen still glows and sends its heartbeat, "Umka, I'm here".
Morning: an update arrives before dawn, one touch wakes the halls room by room. Bridge (trouble): an alarm rang all
night because a lamp blinked twice; even if the line goes down, the story carries on. Last chorus changes its last line
from "ready the moment you call" to "the door is now open to all" / «и открыта для всех навсегда»: the museum opens
its doors to visitors, and (for insiders) the code is open. The hook is a call and an answer: the heartbeat message
itself. EN and RU tell the same story; RU is written natively (other images: «огонёк в темноте до утра»,
«обновка тихо прилетит», «и каждый зал заговорит», «но рассказ мой не уснул»).

**B, "Umka keeps the light for you" / «Умка свет хранит тебе».** Point of view: a narrator talking to the visitor.
Verse 1: you walk into a quiet room, a light comes up, a portrait smiles. Verse 2: a guide with a tablet, the story
turns step by step, and if the outside line goes dark the show goes on. Bridge: at night the screens keep saying
"I'm here", new pictures arrive while the halls sleep, by dawn a new show appears. The chorus is a promise (trochaic,
4 x 7 syllables, the hook first and last).

## Form and timing

[verse 4] [chorus 4] [verse 4] [chorus 4] [bridge 4] [chorus 4] = 24 lines. In A the two hook lines of each chorus are
4 syllables (one bar each), so the song sings like ~21 full lines: about 2:30 at 66 bpm with 2 bars per full line
(bar = 3.64 s). B is ~2:45 (all lines full length). No pre-chorus: the last verse line leads straight into the chorus
(A: "...and sends its heartbeat, slow and deep:" -> "Umka, I'm here").

## Draft 1 and the revisions made while drafting

Each line was scanned by hand against its section's foot before it was kept. Rejected or changed during drafting:

- A chorus RU line 4 tried «и я жду, когда ты позовёшь» (когда́ on a weak position) and «я готов, только ты позови»
  (то́лько clashes) before «позови — я готова всегда» (stresses 3, 6, 9; open «а» at the end).
- A chorus RU line 2: «огонёк в тёмном зале ночном» clashed (тём- on 4); «в темноте, в тишине» fit but lost the rhyme;
  kept «огонёк в темноте до утра», rhyming with всегда (assonance on «а»).
- A verse EN line 2 "the museum sleeps": mu-SE-um put "the" on a strong beat in the wrong place; "the whole museum
  falls asleep" scans.
- A verse RU 2: «...и каждый зал заговорит» after trying «и зал за залом заговорит» (9 syllables, stress on 9).
  «одно касание с утра» comes from the site's "одним нажатием".
- A bridge: draft had "bots kept ringing", "noise is just a bug", "green is not the same as right" (in-jokes the
  listener cannot decode, and "bot"/"bug" are tech words). Replaced with the alarm joke as an image ("a bell rang all
  night long just because a lamp blinked twice") and the site's "works without internet" ("even if the line goes down,
  still the story carries on").
- A last line: "the door is now open to all" (open to visitors; open code for insiders); RU first tried «и открыта я
  всем навсегда», changed to «и открыта для всех навсегда» (word order).
- B RU verse 1 line 4: «и он улыбнётся тебе» had улыбнётся on a weak position (у-лыб-НЁТ-ся); reordered to
  «и улыбнётся он тебе».
- B RU verse 2 line 1 avoided «экскурсовод» (кскурс cluster) in favour of «гид».
- After Kirill's "less technical" rule (arrived mid-draft): removed every component name and the in-jokes that needed
  them ("green tests", "bug"); kept one plain word per version ("update"/«обновка», "tablet"/«планшет»).

## Mechanical checks (round 1, draft versions)

- Loader `scripts/music_spec/lyrics.py` + `dictionary_problems` (CMUdict via `pronouncing` for EN, vowel count and ё for
  RU): no problems in any of the four files.
- `probes/lyric_probe.py` (uses `staged.facts`, `staged.similar_lines`, `staged.rhythm_feasible` with the
  common-practice limits): every line fits its section foot, except intentional spondees ("the LAST DOOR LOCKS", "but
  ONE SMALL SCREEN"). Every line fits 2 bars of 4/4 under the rhythm rules; the 4-syllable hook lines in A also fit
  1 bar. similar_lines pairs all verse lines with each other and the chorus lines with their repeats, so the
  melody-sharing structure is as designed. Outputs: `probes/probe_A_r1.out`, `probes/probe_B_r1.out`.
- RU stress, `probes/ru_stress_check.py` (ruaccent, dictionary + turbo3.1 homograph model): A 2 mismatches, B 0. Both
  are ruaccent errors: «закрыли две́ри» (acc. pl.; двери́ is prep. sing.) and «до утра́ / с утра́». Confirmed in the saved
  ru.wiktionary entries (`docs/research/sources/2026-12-21-lyrics-craft/text/ruwikt-dver.txt`, `ruwikt-utro.txt`).

## Independent review and how it was folded in

Two blind subagents (EN lyric editor; RU native ear), given only the four files and the brief (including the
"less technical" rule). Summaries: `review_en_r1.md`, `review_ru_r1.md`. **Both picked B** (EN: A 5, B 7; RU: A 5, B 6,
7 with fixes). So **B became the main pick** (`umka.v3.*`) and A the alternative (`umka.v3b.*`).

Accepted (all keep the syllable count and stress pattern):

| where | before | after | why |
|---|---|---|---|
| main EN v1 | You walk into a quiet room | You step inside a quiet room | IN-to clashed with the meter |
| main EN v2 | and if the outside line goes dark | and if the world outside goes dark | "outside line" = phone jargon |
| main EN v2 | and step by step | so step by step | too many "and" starts |
| main EN br | and new pictures fly in while they sleep | then new pictures arrive while you sleep | "they" unclear; "and" |
| main EN last | Umka keeps the light for you | Umka keeps a light for you (final line only) | idiom "keep a light on for you"; last chorus twist |
| main RU hook | Умка свет хранит тебе | Умка светит для тебя | «хранить кому свет» unnatural; open «я» end |
| main RU ch | в каждом зале целый день | в каждом зале, каждый день | filler |
| main RU ch | лишь коснись — и о́жил зал | лишь коснись — проснётся зал | о́жил non-normative, ожи́л clashes; reviewer's «вспыхнет» avoided for the «вспх» cluster |
| main RU v1 | шаг — и зажжётся мягкий свет | шагни — зажжётся мягкий свет | «шаг» stressed on weak beat |
| main RU v2 | Вот гид, в руках его планшет | Вот гид ведёт за залом зал | police-report tone, «планшет» |
| main RU v2 | и шаг за шагом свет ведёт | и свет за ним, как тень, идёт | the light follows, not leads |
| main RU v2 | и пусть пропала с миром связь | пусть даже связь оборвалась | «с миром» also means "in peace" (my own catch) |
| main RU v2 | рассказ, как прежде, всё идёт | рассказ, как прежде, не замрёт | «всё идёт» ambiguous; rhyme |
| main RU br | когда все ушли / твердят | когда все уйдут / поют | tense; nagging tone |
| alt EN v2 | a quiet update finds its way | the morning's pictures find their way | jargon |
| alt EN v2 | the halls light up | the lights come up | rooms/halls repeat |
| alt EN br | just because a lamp blinked twice; even if the line goes down | for one lamp that blinked hello; storms may come and cut the line | false alarm made legible and gentle; cluster; storm image from the reviewer |
| alt EN last | and the door is now open to all | and the doors are flung open to all | filler "now" |
| alt RU ch | позови — я готова всегда | позови — я приду, как всегда | gender clash with «он»; «Всегда готов!» echo |
| alt RU last | и открыта для всех навсегда | и останусь я с вами всегда | innuendo in a female voice (reviewer's «буду здесь» put бу́ду on a weak beat, so replaced) |
| alt RU v2 | обновка тихо прилетит / одно касание с утра | рассказ мой новый прилетит / одно касанье поутру | «обновка» = new clothes; «-ние» mushy |
| alt RU br | Раз звонок всю ночь звенел, / потому что свет мигнул; / пусть пропала с миром связь — / но рассказ мой не уснул | Ночь звонок не умолкал — / лампа лишь мигнула раз; / пусть и связь порвёт гроза — / но рассказ живёт у нас | ambiguity, tautology, prose, clusters; keeps the gentle alarm joke and matches the EN storm |

Declined: EN "slow and deep" kept (reviewer called it minor); RU «и улыбнётся он тебе» kept (он could grammatically be
«свет»; the reviewer calls it minor, and every fix lost the rhyme); RU reviewer's storm couplet «Ночь темна, и дождь
стучит» not used (it drops the alarm joke the coordinator listed); tablet stays in EN main, dropped in RU main.

## Mechanical checks (final)

- Loader + dictionary checks: no problems in any file. Outputs `probes/probe_main_r2.out`, `probes/probe_alt_r2.out`.
- Probe: every line of the main pick sits on its foot with no off-beat stress (pyrrhics only, e.g. «для» in the hook);
  alt has only the two intentional EN spondees. All lines fit 2 bars of 4/4.
- ruaccent (`probes/ru_stress_r2.out`): 117 polysyllables, 1 mismatch, «две́ри», a ruaccent error (see above).
- EN/RU line match: every line has the same syllable count in both languages in both versions, and no line is below
  0.75 stress agreement. Differences: RU iambic lines often skip a stress (pyrrhic: x/x/xxx/, e.g. «в темноте»), where
  EN has all four. A melody written to the EN line puts an unstressed RU syllable on beat 3 there, which is acceptable
  (a weak syllable on a medium beat) but a lighter note is better. In the main chorus RU «светит для тебя» puts «для» on
  the 5th position where EN has "light"; same remedy.

## Final texts (plain reading copies)

### Main pick (umka.v3), "Umka keeps the light for you" / «Умка светит для тебя»

```
[verse]
You step inside a quiet room
and pause before a darkened frame;
a light comes up, a portrait smiles
and softly seems to say your name.
[chorus]
Umka keeps the light for you,
every hall, the whole day through;
one soft touch, and rooms awake —
Umka keeps the light for you.
[verse]
A guide walks in, a tablet glows,
so step by step the story turns;
and if the world outside goes dark,
the show goes on, the light still burns.
[chorus]
Umka keeps the light for you,
every hall, the whole day through;
one soft touch, and rooms awake —
Umka keeps the light for you.
[bridge]
And at night, when the people have gone,
all the screens keep on saying: "I'm here";
then new pictures arrive while you sleep,
and by dawn a new show will appear.
[chorus]
Umka keeps the light for you,
every hall, the whole day through;
one soft touch, and rooms awake —
Umka keeps a light for you.
```

```
[verse]
Ты входишь в зал, где тишина,
портрет невидим в темноте;
шагни — зажжётся мягкий свет,
и улыбнётся он тебе.
[chorus]
Умка светит для тебя
в каждом зале, каждый день;
лишь коснись — проснётся зал, —
Умка светит для тебя.
[verse]
Вот гид ведёт за залом зал,
и свет за ним, как тень, идёт;
пусть даже связь оборвалась —
рассказ, как прежде, не замрёт.
[chorus]
Умка светит для тебя
в каждом зале, каждый день;
лишь коснись — проснётся зал, —
Умка светит для тебя.
[bridge]
И ночами, когда все уйдут,
и экраны поют: «Я живу»;
и новинки приходят во сне,
а наутро — уже наяву.
[chorus]
Умка светит для тебя
в каждом зале, каждый день;
лишь коснись — проснётся зал, —
Умка светит для тебя.
```

### Alternative (umka.v3b), "Umka, I'm here" / «Умка, я здесь»

```
[verse]
The last door locks, the lights go down,
the whole museum falls asleep,
but one small screen is glowing still
and sends its heartbeat, slow and deep:
[chorus]
Umka, I'm here,
just a light in the dark of the hall.
Umka, I'm here,
and I'm ready the moment you call.
[verse]
Before the dawn, while no one sees,
the morning's pictures find their way;
then just one touch, and room by room
the lights come up and greet the day.
[chorus]
Umka, I'm here,
just a light in the dark of the hall.
Umka, I'm here,
and I'm ready the moment you call.
[bridge]
Once a bell rang all night long,
for one lamp that blinked hello;
storms may come and cut the line,
still the story carries on.
[chorus]
Umka, I'm here,
just a light in the dark of the hall.
Umka, I'm here,
and the doors are flung open to all.
```

```
[verse]
Закрыли двери, свет погас,
музей уснул, и всё молчит,
но в темноте горит экран
и, словно сердце, он стучит:
[chorus]
Умка, я здесь,
огонёк в темноте до утра.
Умка, я здесь,
позови — я приду, как всегда.
[verse]
Пока темно, пока все спят,
рассказ мой новый прилетит;
одно касанье поутру —
и каждый зал заговорит.
[chorus]
Умка, я здесь,
огонёк в темноте до утра.
Умка, я здесь,
позови — я приду, как всегда.
[bridge]
Ночь звонок не умолкал
лампа лишь мигнула раз;
пусть и связь порвёт гроза —
но рассказ живёт у нас.
[chorus]
Умка, я здесь,
огонёк в темноте до утра.
Умка, я здесь,
и останусь я с вами всегда.
```

## Notes for the singing stage

- Sing «Умка» as У́мка. Russian «здесь» (alt hook) ends in «сь» after «зд»: hold the «е», keep the coda short.
- Alt hook lines are 4 syllables: give them one bar, or ACE stretches them into melismas.
- Chorus (main) is identical three times; only the last line of the last chorus changes in EN ("a light"). RU last
  chorus is identical.
- Words that might still blur in RU: «оборвалась» (рв), «прежде» (жд), «зажжётся» (жж); none sits on a held line end.

## Files written

- `data/song_spec/lyrics/umka.v3.en.txt`, `umka.v3.ru.txt` (main pick), `umka.v3b.en.txt`, `umka.v3b.ru.txt` (alternative)
- `exp_output/lyrics_v3/`: `progress.md`, `report.md`, `review_en_r1.md`, `review_ru_r1.md`,
  `plain/*.r1.txt` (round-1 drafts as reviewed; note r1 file names follow the draft labels, A = umka.v3.r1, B = umka.v3b.r1),
  `plain/*.final.txt`, `probes/lyric_probe.py`, `probes/ru_stress_check.py`, `probes/*.out`
- `docs/research/sources/2026-12-21-lyrics-craft/` (raw, text, cards, fetch-log for 10 fetches incl. 3 failed 404s)
