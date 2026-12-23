---
status: live
topic: music-generation
---

# Product strategy: does the playground lead to a jingle writer?

Kirill, 2026-12-23: "What are possible products. Can we research that. Better yet we need to product strategy. A skill. How
are products formulated. I want that idea tested again a jingle writer. So playground into jingle writer is my current
strategy that needs structured evaluation based on known techniques."

Method: the product-strategy-session workflow, cut down for one person: market and jobs, options, scoring, riskiest
assumption, cheapest test. The rules below were written before any research came back.

## The strategy as a claim that can fail

People come to a free playground, learn by changing one thing in a whole song, and some of them go on to use (later: pay
for) a tool that writes a jingle for something they care about.

It rests on these assumptions. Any one can sink it.

| # | Assumption | What would show it is false |
|---|---|---|
| A1 | The people who play with theory are, or know, people who need a jingle | The two groups have different jobs, places and budgets |
| A2 | People who need a jingle are badly served today | Cheap tools or people already give a good enough result in minutes |
| A3 | They value control and reasons, not only a finished file | Buyers ask for speed, choice and rights and never for control |
| A4 | Our quality is good enough: name clear, no barks, right mood | Listeners prefer a one-prompt rival in a blind test |
| A5 | We may sell the output | A licence or a law in the chain forbids it or makes it unsafe |
| A6 | Making one costs less than it is worth | GPU time, retries and human picking exceed the price |

## Options to compare

- P1 Playground alone (learning tool).
- P2 Playground into jingle writer (the current strategy).
- P3 Jingle writer alone, no playground.
- P4 Done-for-you jingles: we run the pipeline, the customer gets the song.
- P5 Songwriting assistant for makers: explains and overrules every step (nearest to songfirst).
- P6 Checking tool for sung AI songs: is the name clear, are there holes, wrong stresses.
- P7 Song material for teachers and schools.
- Others the research turns up.

## Scoring, fixed in advance

Each option 1-5, with the evidence named; no evidence scores 2 at most.

| Criterion | Weight |
|---|---|
| A real, frequent, painful job | 3 |
| Weakness of today's alternatives | 3 |
| Our advantage: something we have that others lack | 2 |
| We can reach the people | 2 |
| Cost and risk to a first usable version | 2 |
| Fits Kirill: a tool for himself, no selling at the start | 1 |

## What decides

- **P2 stands** if A1 has at least some evidence and P2 beats both P1 and P3. If P3 beats P2, the playground is a separate
  project and not a funnel.
- **P2 falls** if A2 or A5 is false.
- Whatever wins, the next step is one cheap test of its riskiest assumption, not a build.

## Who it is for (Kirill, 2026-12-23, before any research result was read)

Asked whether the user is a business owner who wants a finished jingle or someone who enjoys making it, Kirill answered:
"Someone who is wondering why they were studying music for couple of years if AI can do it better than them. Someone who
either is writing jingles or looking into it. Someone who tried the "don't need professional to do it, just ask LLM" and
found the results wanting and now wants a pro, but everything done 3 times faster and cheaper."

My reading (inference, not Kirill's words): two sides of one market.

- **The maker, who uses the tool:** has a few years of music study, writes jingles or is considering it, and doubts
  that the skill is still worth anything.
- **The client, who pays the maker:** tried a one-prompt tool, was disappointed, and wants a professional's result in a
  third of the time and at a third of the price.

The product would be neither "AI writes your jingle" nor "learn theory", but a tool that makes a trained person's
judgement count: they decide, the machine does the slow work, and the client gets it sooner.

### What this changes

New option, added before results: **P8, a jingle workbench for trained makers.** The six criteria and their weights stay
as fixed above. P2 now means playground into P8.

| # | Added or changed assumption | What would show it is false |
|---|---|---|
| A1' | A playground attracts people with some training who might make jingles | It attracts beginners. Our two lessons explain a dominant chord, which a trained person already knows |
| A3' | Makers want to keep the decisions and hand over the slow work | They want either full control in their own studio software or none |
| A7 | Clients let down by one-prompt tools exist, and go to a person next | They try another tool, settle for the result, or drop the idea |
| A8 | The slow part of a maker's job is something we do (drafts, versions, demo vocals, checks) | The time goes on the brief, client revisions, mixing or finding clients |
| A9 | With our tool a maker is about three times faster, at a quality the client accepts | A timed job shows less, or the client prefers the old way |
| A10 | Lower prices leave the maker better off | Cheaper jobs without more of them mean the maker earns less |

A9 can be measured: the same brief done twice by makers of similar skill, with and without the tool, timed, then judged
blind by someone who buys such work.

## What the playground is for (Kirill, 2026-12-23, before any research result was read)

"The playground makes someone who likes music into someone who writes it. It is a way to create those jingle writers the
final product is for out of a guy who knows how to strum 3 cords on a guiar."

This corrects my reading above. The playground is not there to find trained makers; it makes them. The objection that it
attracts beginners is withdrawn: beginners who already play a little are the intended entry.

The strategy as a chain, each link able to fail:

1. Someone who plays three chords comes and stays (A1'').
2. They go from hearing a difference to writing something of their own (A11).
3. What they write with the tool is good enough that a client prefers it to a one-prompt AI song (A12).
4. They want to do it for other people, and clients reach them (A13).

| # | Assumption | What would show it is false |
|---|---|---|
| A1'' | Hobby players want to write, and something stops them that we can remove | They are happy playing other people's songs, or stop for lack of time |
| A11 | Playing with one decision at a time leads to making a whole short piece | People enjoy the lessons and never write anything |
| A12 | A newcomer with the tool beats one prompt, in a blind choice by a buyer | The buyer cannot tell, or prefers the prompt |
| A13 | Some of them want paid work, and can get it | It stays a hobby; or clients want a portfolio they do not have |

A1' is replaced by A1''. The person with years of study remains a second way in, at link 3.

What follows for the product (my inference): today's two lessons stop at link 1. They let a visitor hear and choose, but
nobody writes anything. The missing piece is a path that ends with a visitor's own 15-second jingle.

Cheapest test of links 2 and 3 together: one hobby player, one real brief, our pipeline run by hand behind them. They
make every decision. Then someone who might buy a jingle chooses blind between theirs and a one-prompt song from the same
brief. One person proves nothing in general, but a failure would show where the chain breaks.

## Two doors (Kirill, 2026-12-23, before any research result was read)

"If you already know what the dominant cord is we show you why our product is different from "1 prompt AI", if you don't
we teach you."

One product, one opening question, two ways in, both ending at the workbench:

- **You don't know:** the lessons, each one a decision in the visitor's own short piece.
- **You know:** a demonstration that the knowledge is worth something here. Change the chord before the end, keep
  everything else, hear the result.

My notes (inference):

- **The second door does not exist yet.** The first exists in part: two lessons, nothing written by the visitor.
- **The difference must be shown, not claimed.** Same brief, a one-prompt song beside ours, then one precise change
  asked of both.
- **"You can't edit a one-prompt song" is not safe to say.** The prior-art scan found that Suno Studio 2.0 offers MIDI
  clips and stem splitting. The claim has to be narrower: here each decision is named, explained, checked and yours to
  overrule. To be checked hands-on before it is used.
- **Our own weak point is the same one.** An exact one-change comparison holds for the score and the sung guide. In the
  finished recording other things change as well. The second door must either stay on the guide or show that a finished
  recording keeps the change and most of the rest (assumption A14, measurable now).
- **Opening question:** let people hear it rather than test them. Play two endings and ask what changed. Whoever can name
  it goes to the second door; everyone else goes to the first, without having failed anything.

## Parked (Kirill, 2026-12-23): come back once all other tasks are done

"Let's write this down and come back to it once all other tasks are done." Nothing below starts before that.

Where to pick up:

1. Read the research reports (jingle market; learners and makers; rights) and score the options with the criteria fixed
   above.
2. Experiment for the second door (A14): finished recordings of one song with and without the dominant, same settings and
   seeds. Does the changed chord survive, and how much else moves? Proposed, not approved.
3. Test of links 2 and 3: one hobby guitarist, one real brief, a blind choice against a one-prompt song. Open question to
   Kirill: who could that person be?
4. Try Suno's editing hands-on before claiming any difference from it.
5. Design the missing part of the playground: a path that ends with the visitor's own 15-second jingle, and the opening
   question that leads to the two doors.

Research reports, saved as they arrive and not yet scored:

- Rights: `2026-12-23-rights-check-pipeline-output.md`
- Jingle market: `2026-12-23-jingle-market.md`
- Learners, funnels, other products, methods: `2026-12-23-playground-funnel-and-products.md`
