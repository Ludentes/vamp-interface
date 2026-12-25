---
status: live
topic: music-generation
---

# Playground: saving what listeners say (design, 2026-12-25)

Builds the "first version" of `docs/research/2026-12-24-listeners-through-the-playground.md`. Kirill, 2026-12-25: "For now let's focus on playground."

## Slices

1. **Server and saved lesson answers** (first).
2. **"Help us choose"**: blind pairs with a hidden repeat, "no difference", and "which genre do you hear?".
3. **"Something sounds wrong"** in every player.
4. **Report**: one command. A first, plain one comes with slice 1.

## Parts

- **`playground/server/serve.py`**: Python's own library only, so an office box needs nothing but Python. Shows the built page and takes answers into one SQLite file. Understands byte ranges, or finished recordings could not be wound forward.
- **`playground/src/answers/outbox.ts`**: every answer goes into the browser's storage first, then to the server; what fails is sent again later. The server keeps each answer id once, so sending twice does no harm.
- **`playground/server/report.py`**: totals only.

## An answer

`{id, kind, question, answer, detail}` with the listener's random number and page language. `kind` is `lesson`, `pair`, `genre` or `fault`. For a lesson the answer is the English text of the choice, not its number, so a reworded choice shows up as a new one. If someone answers again, the last one counts; the earlier ones stay in the file.

## Rules

- No name, no e-mail, no address, no clock time: the day only. The server writes no visitor log.
- The random number comes from `getRandomValues`: `randomUUID` needs https, which an office address does not have.
- **On a site without this server nothing is kept and nothing is promised:** the page asks the server first, and shows "your answers are saved" only then.
- Only JSON requests are taken, at most 64 KB and 100 answers at once, so another web page cannot post here unnoticed.
- The answers file stays out of git.
- My calls, open to change: port 8300; at most 500 waiting answers in a browser.

## Not in this slice

Seconds listened (comes with "Help us choose", where it matters), limits per person, live takes, https.
