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

## "Help us choose"

- **First questions** (Umka songs made with CHiAKi, seeds 1-8): plain or softer guide voice, our or the authors' rounding (each over a blues, a jazz song in Russian and one in English), a guide with held chords or with the voice alone (six genres). Old against new words is left out: a listener would judge the words, not the sound.
- **Excerpts of 17 to 21 seconds**, cut at the same second between sung lines, all at -20 LUFS.
- **An answer counts after three seconds of each recording.** Seconds heard and what the person listens on are saved with it.
- **One person is one vote a question**, however many rounds. The repeat is no vote; it shows how steady people are.
- The page and the file names do not tell which side is which. The key stays on the computer that makes the report.
- Genre answers are counted as answers, not as people, and say so.

## "Something sounds wrong"

- In every player: lessons, the song page, each step's recording, the blind questions. Only where answers are saved.
- The first tap keeps recording, version and second; the second tap says what it was: trembles, wrong word, wrong note, noise, something else. "Wrong note" is my addition to the plan.
- The report joins marks at most three seconds apart into one place and counts people, not taps.

## Not in this slice

Limits per person, live takes, https.
