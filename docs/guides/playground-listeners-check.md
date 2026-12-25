---
status: live
topic: music-generation
---

# Try the listeners' playground by hand

About ten minutes. Everything runs on this computer; nothing goes to the internet.

## Start

```bash
cd ~/w/vamp-interface/playground
pnpm build
python3 server/serve.py --answers /tmp/try.sqlite
```

Open http://127.0.0.1:8300. `/tmp/try.sqlite` keeps the trial apart from real answers.

## Look at

1. **Front page.** "Help us choose" stands below the lessons. The foot of the page says that answers are saved.
2. **A round.** Open "Help us choose" and pick what you listen on. In a pair, play A for a few seconds, then B: B must carry on from the same place. The answers become usable after three seconds of each. There are six questions; the last repeats the first with A and B swapped.
3. **Something sounds wrong.** In a lesson, press Play, then "Something sounds wrong", then one of the words. The second of the first tap counts.
4. **A lesson.** Answer it, then change your answer. Only the last one counts.
5. **The server away.** Stop it with Ctrl+C, answer one more question on the open page, start it again with the same command. The answer arrives within half a minute.
6. **The other language.** Switch it at the top right in the middle of a round: the texts change, the question stays.

## The eleven lessons

Open each one from the front page, answer, and open "Show the answer" at the end. By ear, check:

| Lesson | You should hear |
|---|---|
| How does a phrase end? | A comes home; B stops one step short; in C the band goes elsewhere under the same last note |
| Major or minor | B is brighter; the singing in bars 19 to 26 is the same in both |
| What are blue notes? | in A the voice leans against the band; the band itself is the same |
| What is swing? | the cymbal between the beats is even in A, late in B |
| Why does a tune stay in your head? | in B the second line begins like the first, in A it does not |
| Verse, chorus, middle | in B the voice climbs and the key changes in bar 19; in A it does not |
| Why do some words fit a tune | B leans on the wrong syllables in the first half of each line |
| What makes a genre? | the same singing part with a rock, a pop and a bossa nova band; no volume sliders here |

Tell me three things especially: in the lesson about phrase ends, does A sound finished under the word "go" (the piano
plays its home chord without the home note there); do blue notes sound like blue notes and not like mistakes, and do you recognise the three
genres? Nobody but the programs has checked that yet.

## Under the hood

For you and two or three people who know language models. Do not explain anything beforehand. The start page is
http://127.0.0.1:8300/#/hood, and the front page links to it below the lessons.

1. **Start page.** Play the recording, then "Play just the word": you hear «флешки» and it stops by itself.
2. **"Where do the words live?"** Play, switch between A, B and C, answer. Before the answer nothing says what was changed.
3. **After the answer.** In B you hear the tune without our words; in C the words are there.
4. **The map.** Choose B, then C: seven crosses move. Tap a dark square, then a white one, and compare the two shares.
5. **The other language, and a phone.** Same numbers, nothing cut off.

Then ask the person two questions, without help: **where do the words enter, and what was C for?** Watch whether they read
the numbers and the map or only play the sounds. If most only play the sounds, we stop here and build no more of these pages.

## Report

```bash
python3 server/report.py /tmp/try.sqlite
```

You must see your votes with the real names of both sides, whether you answered the repeated question the same way, the
genres you heard, and the marked places with their seconds.

## For the office

```bash
python3 server/serve.py --host 0.0.0.0
```

- Colleagues open `http://<this computer's address>:8300`. The firewall must let port 8300 in.
- On another computer copy `playground/dist` and `playground/server`, then add `--pages dist`. Python 3.10 or newer is enough.
- Answers: `playground/server/answers.sqlite`. Copy it to a safe place now and then, together with `playground/choose/key.json`.
- Ten people show only a clear preference (table in `docs/research/2026-12-24-listeners-through-the-playground.md`).

## Not tested

A real iPhone or Safari, a slow Wi-Fi, more than one real person at once (40 at once only by a program).
