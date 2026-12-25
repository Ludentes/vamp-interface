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
