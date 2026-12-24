---
status: live
topic: music-generation
---

# Many listeners through the playground (idea, 2026-12-24)

Kirill: "I have another strategy. I plan to give our playground to different people. If they can save the results and report (as automatic and comfortable for saving as possible) we can get better results."

It answers the finding of the same day that one listen from one person is not reliable (`2026-12-24-rewrite-lost-words.md`). Status: place decided, not built.

## Where the playground stands

A static page: lessons in Russian and English, versions A/B/C in sync, a question before each explanation. Answers are not saved anywhere and there is no server part.

## Proposal

- **Nothing to save by hand.** Every click is kept in the browser at once and sent in the background; without a connection it is sent later. No login, no "send" button.
- **Two sources.** (1) The answers people already give in lessons. (2) A short "Help us choose" page: about five blind pairs, two or three minutes, "A / B / no difference".
- **"Something sounds wrong" button** in the player. It records song, version and second by itself; the listener taps one word (trembles, wrong word, noise, other). This gives us places, which a preference does not.
- **Built-in honesty.** Random order, same loudness, one pair repeated with A and B swapped. The repeat tells how steady listeners are; nobody is thrown out quietly.
- **What is stored:** a random number per browser, language, answers, seconds listened, time. No name, no e-mail, no IP address in our data. One line on the page says so.
- **Result:** a small table per pair: votes, share, how steady the repeats were, marked places. Raw answers stay out of the public repository.

## How many listeners

One vote per person and pair, two-sided 5 % test, about 80 % chance to see the difference:

| If this share really prefers one version | Votes needed |
|---|---|
| 75 % | about 30 |
| 65 % | about 90 |

So ten friends can show only a very clear preference, or a fault that several mark at the same second. Close calls need more people. Several answers from one person do not count as several people. Friends are not the public either: they can find faults, but not tell what the market likes.

## Before others get it

- The sung parts must use a voice whose terms allow it, with the credit (backlog, *Before the playground goes online*).
- Answers need a small receiving program on a server, since the page itself is static.
- Kirill decides when anything goes online.

## Decided: the office network

Kirill: "I'll run it at work on office network. With a couple of boxes with GPUs available in the network."

- **One small server** serves the page and receives the answers, in one file database on that box. It needs no GPU. Everybody opens one address; nothing goes to the internet.
- **Checked in the code:** the player uses only plain browser audio, nothing that needs https, so an ordinary office address works. The random number must not come from `crypto.randomUUID` (https only); `getRandomValues` works.
- **GPU boxes, first version: work ahead, not live.** They make and score takes in advance, so each question can be asked with several seeds. That removes the weakness of today's test (one seed). One cover takes 3-5 s on our 5090; other cards not measured.
- **GPU boxes, second version:** a visitor changes something and hears a new take. It needs a queue, checks before playing, and a limit per person. Only after the first version is used.
- **What office listeners can tell:** faults, and which of two versions sounds better. They know the product and each other, so they are weaker judges of whether a stranger would like the song. Headphones or loudspeaker is asked once: a slight tremble is hard to hear on a laptop.
- **Anonymous among colleagues:** with few people, even a random number plus the time can point to a person. So the report shows only totals, and time is stored by day.
- The voice terms still count inside a company: CHiAKi with the credit, not Awata.

## First version

1. Server: page plus answers, tests for lost connection and double sending.
2. "Help us choose" page: blind pairs from a list file, hidden repeat, "no difference".
3. "Something sounds wrong" button in every player.
4. Lesson answers saved too.
5. Report: one command, totals and marked seconds.
6. First questions: CHiAKi with and without added vibrato; blues old and new words; K = 2 or 3; the two ways of rounding the codes. Three seeds each.
