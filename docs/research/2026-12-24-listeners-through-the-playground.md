---
status: live
topic: music-generation
---

# Many listeners through the playground (idea, 2026-12-24)

Kirill: "I have another strategy. I plan to give our playground to different people. If they can save the results and report (as automatic and comfortable for saving as possible) we can get better results."

It answers the finding of the same day that one listen from one person is not reliable (`2026-12-24-rewrite-lost-words.md`). Status: proposal, nothing built, nothing online.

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

## Open

How people open it: a private link on Kirill's own server, or only on devices Kirill hands over. The first needs the receiver online; the second can save on the device.
