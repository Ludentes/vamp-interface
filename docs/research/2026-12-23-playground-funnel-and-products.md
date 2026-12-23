---
status: live
topic: music-generation
---

# Funnel and product research (searched and fetched 2026-12-23)

**Where things are**
- Sources are in `/home/newub/w/vamp-interface/docs/research/sources/2026-12-23-product-strategy/`. Mine are mostly `f-*`, plus `aria-paper`, `codecademy-100k`, `speero-codecademy`, `cdm-ableton-learn`, `djtechtools-learning-music`, `hooktheory-about` and `weintrop-2019`. Failed fetches are in `fetch-log.jsonl`. The `j-*` files there are not mine.
- Progress is in `/home/newub/w/vamp-interface/exp_output/product_strategy/progress-funnel.md`.
- Nothing is committed.

**Strength labels**
- **S** = first-hand data, sizeable and relevant.
- **M** = first-hand but self-reported or indirect.
- **W** = vendor, anecdote or old.
- **(snippet)** = seen only in search results, not saved or checked.

"Inference" marks my reading; everything else is sourced.

## Bottom line (inference)

- I found no case of a free learning tool with a published conversion rate into a creation tool.
- A1 (learners need jingles) has no positive evidence.
- The chain "three chords → writer → paid jingle maker" has an unmeasured middle and a weak end.
- Trained makers keep the composing and hand over the technical work. Our pipeline mostly automates composing.
- The next step should be a test of whether one hobby player finishes a 15-second piece, not a build.

## Verdicts

| Assumption | Verdict |
|---|---|
| **A1** the people who play with theory need jingles | **Unknown, leaning against** |
| **A1''** hobby players want to write, and we can remove what stops them | Wanting: **supported** (medium-weak). Removing the blocker: **unknown** |
| **A11** playing with one decision leads to making a piece | **Unknown**; base rates for finishing are low or unmeasured |
| **A13** some can get paid work | **Possible for a few**; evidence leans against it as a likely outcome |
| **A3'** makers keep decisions and hand over slow work | **Partly supported**, with an important catch (see below) |
| **A1'** | Withdrawn, as instructed |

### A1: strongest on each side

**For**
- Suno guides list business jingles and podcast themes among uses, next to personal songs. W (snippet), and it concerns Suno users, not theory learners. https://fortune.com/2026/06/04/suno-ai-and-the-future-of-music-5-4-billion-valuation-eye-on-ai/
- Makers who use these tools also write for clients, for example a Hooktheory-profiled user with a Taco Bell commercial. W (snippet); it was a cover, not an original. https://www.hooktheory.com/blog/logan-grime/

**Against**
- A search of the Hooktheory forum for "jingle" returned 5 posts: app chimes, one uploaded TheoryTab of an existing jingle, and one remark about computer-written songs. None is about writing a jingle. "Birthday" returned 0 posts; "podcast" and "wedding" returned nothing about making music for one. M-weak (one forum, its own search). `f-hookforum-search-*`
- The "commercial" posts are mostly licensing questions, which shows some care about commercial use but no stated jingle job. M.
- Across 1,003 comments on four large Hacker News threads about Ableton Learning Music, one matched jingle, client or advert, and it was unrelated. W. `f-hn-item-*`

## Learning-to-tool funnels

| Case | What was measured | Same people learning and buying? | Strength, URL, date |
|---|---|---|---|
| Ableton Learning Music (2017) | Attention only. HN stories scored 2106, 1176, 1085 and 441 points. 19 languages. "Export to Live" button. **No conversion figure found.** | Unknown | S for attention, none for conversion. https://cdm.link/ableton-learn/ (2026-07); https://djtechtools.com/2017/05/10/ableton-launches-learning-music-production-education-web-app/ (its "drastically more likely" line is opinion) |
| Hooktheory books, TheoryTab, Hookpad | 7k Hookpad users wrote 33k songs in one month. Aria: 3k users, 318k suggestions, 74k accepted. No book-to-Hookpad conversion published. | Founders built the books and the tool together; overlap not measured | S for use. https://arxiv.org/pdf/2502.08122 |
| Codecademy | Over 45M learners, over 100k Pro subscribers, over $30M sales run rate. A former growth head says very few upgraded before trials existed. | Same product; small minority pay. My ratio of about 0.2% mixes cumulative learners with current subscribers, so treat it as order of magnitude only. | M. https://prnewswire.com/news-releases/codecademy-reaches-100-000-paid-pro-subscribers-301009944.html (2020-01); https://speero.com/post/how-codecademy-saw-5x-growth-with-strategic-testing (2020-11) |
| Duolingo | About 9% paid penetration | Learning is the product, so it is not a funnel to another tool | M. https://www.fool.com/investing/2026/02/16/3-key-takeaways-from-duolingos-2025/ |
| Figma | Two-thirds of 13M+ monthly actives are non-designers. Free for students and educators. **No student-to-paid rate seen.** | The S-1 shows spread beyond the trained core, not a learning funnel | M (SEC page refused the saver with 403 and was too large for WebFetch; read via secondary). https://www.saastr.com/top-10-interesting-learnings-from-figmas-s-1-that-you-may-have-missed (2025-07-31) |
| Yousician / GuitarTuna | 20M combined monthly users (company). **No tuner-to-lessons conversion found.** | Unknown | W (snippet). https://techcrunch.com/2021/04/28/yousician-series-b/ |
| Crew → Unsplash (success) | A free tool became the top source of paying customers. Side projects near 40% of revenue (self-reported, snippet). | **Different uses, but the audience was chosen to be buyers** (tech founders), not photo experts | M-W. https://medium.freecodecamp.org/the-unsplash-formula-how-crew-went-from-almost-broke-to-getting-5-million-visitors-ec4db8e7d6cd |
| Scratch → text programming (failure to carry over) | Faster early learning, no significant difference in final achievement | n/a | M (snippet). https://doi.org/10.1145/2677087 (2015); related: `weintrop-2019` |
| Indie free tools (failures) | Examples: traffic from non-buyers; a free invoice tool attracting freelancers while the paid product targets SaaS founders | No | W (snippet). https://dev.to/jak220/week-1-of-launching-emailcheckdev-what-i-learned-3nnc |

**Inference:** where a free tool fed revenue, the audience was picked for being the buyer, or learning was itself the product. Our playground-to-jingle chain is neither yet.

## Who uses theory and music-learning tools

- **Teachers and school classes are visible Hookpad users.** Forum searches show assignment, classroom and grading posts from 2016 to 2026. M. `f-hookforum-search-teacher`, `-student`
- **Songwriters and producers use Hookpad to sketch.** In a 2024 price thread, users write albums with it, export MIDI to a DAW, or use it while working 40+ hours a week. M, self-selected. https://forum.hooktheory.com/t/why-hookpad-subscribtion-is-that-much-expensive-what-are-the-reasons-that-keep-you-using-this-program/8524
- **What they complain about:** price relative to DAWs or Scaler, subscriptions on principle, sluggish web app (same thread). Activation and classroom bugs (forum).
- **What they pay for:** band sounds, MIDI export, the sketching speed. Hookpad is about $5/month, $49/year or $149 once per third-party reviews (W); current prices are in the earlier prior-art doc.
- **Trained people do use it, and so do beginners.** Aria interviewees used it to get past creative blocks and rarely took suggestions verbatim. A classically trained pianist on HN found Learning Music "addictive" because it covered production they didn't know. W-M.
- **Spending:** MIDiA says the average creator spends over $600 a year on creation, distribution and promotion tools, in a $4.1B market (2022). Enthusiasts spend 8% more on music-making tools than career aspirants. M, not theory-specific. https://midiaresearch.com/blog/why-the-creator-tools-and-services-market-is-bigger-than-you-think-and-it-is-not-ai
- **Not found:** any breakdown of theory-tool users by hobbyist, producer, teacher or parent. Nothing on parents.

## A1'': do hobby players want to write?

**For**
- In a survey of 292 guitarists and 307 pianists, almost 90% of guitarists wrote or planned to write music, and 13.5% had no intention to learn (40% for pianists). M; sampling likely self-selected. https://www.psypost.org/pianists-have-greater-desire-to-learn-but-feel-less-competent-than-guitarists/

**Against or limiting**
- A Fender study found 61% only want to learn songs to play alone or socially. W-M (vendor, about 2018, snippet). https://www.fender.com/newsroom/271667-guitar-isn-t-dead-research-shows-learning-to-play-helps-us-live-better-lives/ (fetch failed 403)
- A survey of 2,076 players: 27.6% see guitar as creative expression. Playing barriers include time (12%) and physical difficulty (about 20%). W. https://acousticlife.tv/guitar-survey-why-people-play/ (2024-01)
- Fender says 90% of beginners give up within a year. W (company claim). https://musicradar.com/news/90-of-beginner-guitar-players-give-up-within-a-year-says-fender (2019)

**Not found:** any data on what stops hobbyists from writing songs.

## A11: from playing to finishing something

| Setting | Rate | Note |
|---|---|---|
| Scratch | More than one-third of accounts had shared a project (May 2012) | A creation-first tool, so likely a ceiling for us. M (snippet). https://arxiv.org/pdf/1507.01282 |
| MOOCs | 3.13% completion in 2017-18 | Not creative courses. S. https://insidehighered.com/digital-learning/article/2019/01/16/study-offers-data-show-moocs-didnt-achieve-their-goals |
| All consumers | "Less than 5%" create and upload | W, unsourced blog. https://musicindustryblog.wordpress.com/tag/bandlab/ |
| BandLab | About 17M tracks created monthly (company); no share of users who finish | W |
| FAWM (14 songs in 28 days) | Over 250,000 songs since 2004; no completion share | M. https://help.fawm.org/ |

**What raised creation**
- Scratch users who remix more have wider command repertoires (2.4M projects; correlational). This is about learning, not finishing. M. https://arxiv.org/pdf/1605.08766
- FAWM relies on a deadline and a community. No controlled evidence.
- **Inference:** "change one thing in a whole song" is a remix. Ending each lesson with a saved, shareable own version and a short deadline is a reasonable, untested design.

**Not found:** completion data for GarageBand, BandLab, songwriting courses (Pattison's Coursera course shows about 147k enrolled, no completion figure) or Ableton's playground.

## A13: hobbyists becoming paid makers

- **All online freelancing:** of 163M registered profiles, about 19M ever got work and 5M completed 10+ projects or earned $1,000+. That is about 12% and 3% (my arithmetic). A later revision gives 14M and 3.3M. S, but all categories and around 2020. https://arxiv.org/pdf/2103.12648v2
- **BeatStars:** over $50M cumulative payouts and over 340,000 active sellers (2019, snippet). That averages under $150 each (inference; the distribution is surely skewed). Success stories exist. https://uk.news.yahoo.com/beatstars-making-bank-stable-music-150000645.html
- **Streaming:** 88% of 253M tracks got 1,000 streams or fewer in 2025. S. https://www.hypebot.com/hypebot/2026/01/luminate-reports-music-streaming-saturation-2025-2026.html
- **Generative AI and gig demand (all snippet):**
  - Upwork contracts fell 2% and earnings 5% in exposed occupations (Hui, Reshef, Zhou). https://pubsonline.informs.org/doi/full/10.1287/orsc.2025.20566
  - Job posts fell 21% for writing and coding and 17% for image work (Demirci et al.). https://www.brookings.edu/articles/is-generative-ai-a-job-killer-evidence-from-the-freelance-market
  - No audio figure found.
- **Price floor in Russian:** a vendor article says a studio jingle costs 30,000–150,000 ₽ over two to three weeks, against 12–50 ₽ and three minutes with AI. W (promotes a service). https://vc.ru/services/2952687-brendovye-dzhingly-neyrosetyu
- **Not found:** the share of stock-music or Fiverr music sellers who ever earned anything.

## A3': what makers hand over and refuse

| Survey (who ran or paid) | Result | URL, date |
|---|---|---|
| Sonarworks with Sound On Sound, 1,194 creators (vendor) | Use: restoration 58%, mixing 38%, mastering 34%, composition tools 21%. Preferred future: AI as a tool 58%, major automation with oversight 21%, full automation 9%. Authorship valued. | https://www.sonarworks.com/blog/research/future-music-production-human-producer-survey-2026 |
| Tracklib (sample vendor), about 1,700 producers | 82% against full-song generation; 32% use AI; 6% use generative tools | https://tracklib_1.prowly.com/435412-global-study-reveals-music-producers-are-rejecting-ai-only-6-use-generative-tools (2025-11; snippet, fetch failed 404) |
| Muse Group (owns MuseScore and Ultimate Guitar), 1,200 US musicians | 70% use AI; of those, 54% for noise cleanup; majority oppose replacement | https://www.aimusicpreneur.com/wp-content/uploads/2026/04/Musicians-on-AI-Tools-in-Music-Report-by-Muse-Group.pdf (secondary write-up) |
| GEMA and SACEM (collecting societies; Goldmedia), 15k members | 35% used AI, 19% refuse; over half under 35 | https://www.gema.de/documents/d/guest/gema-sacem-goldmedia-ai-and-music-pdf (2024) |
| **Against:** LANDR (vendor, own community), 1,241 | 87% use AI; 29% use song generators | https://landr.com/ai (2025-10); "66% use it creatively" is secondary |
| **Against:** Berklee BEATL with Adobe support, 1,003 (video-focused) | About 33% use AI for ideas, 31% for lyrics, 26% for full backing tracks in finished work; 92% of full-time creators use AI somewhere, 56% of beginners | https://www.hollywoodreporter.com/music/music-news/how-many-musicians-use-ai-1236616294/ |

**Catch (inference):** resistance centres on composing and lyrics, which is what our pipeline drafts. Sell it as "every draft is yours to overrule", or move effort to guide vocals, checks and versions. No survey is specific to jingle writers.

**Where jingle time goes:** one advertising composer says the revision process makes or breaks client relationships. W-M, older piece with no timing. https://newmusicusa.org/?p=277427 (fetched). That supports testing "fast versions" for A8. No time-per-jingle data found.

### "Why did I study music?"

**No prevalence figure found, and nothing on people leaving because of AI.** The proxies:
- 79% of PRS members (2,630+) worry about AI competing and 76% expect harm to livelihoods (Feb 2026; secondary, the PRS page is script-only). https://www.side-line.com/ai-in-dark-music-scene-survey/
- Over 425 Berklee students and alumni petitioned against an AI songwriting elective (2026). https://gizmodo.com/berklee-college-of-music-offers-ai-course-students-are-pissed-2000746946
- **Counter-evidence:** among 392 Chinese vocal students, perceived replacement averaged 2.84 of 7 (below midpoint), although AI anxiety tracked employment anxiety (r = 0.68). M. https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2026.1923159/full

### Tools already sold to trained makers

| Tool | Price | Reception |
|---|---|---|
| Synthesizer V Studio 2 Pro ("full creative control") | $99 once. https://dreamtonics.com/synthesizerv/ | No review checked |
| ACE Studio (AI vocals) | About $17–28/month (aggregators disagree; vendor page empty to the saver) | Not checked |
| Suno Premier with Studio ("full creative control") | $30/month, $24 annual. https://suno.com/pricing | MusicTech 6/10: unpredictable but sometimes transforming. https://musictech.com/reviews/digital-audio-workstations/suno-studio-review/ |
| Staccato (text-to-MIDI) | $12–15/month (snippet) | Not checked |
| LANDR Composer | $149 (snippet) | Mixed on control |
| Hookpad Aria | Add-on to Hookpad | 23% of suggestions accepted (74k of 318k) |

## Products

| Product | Job and who has it | Today's alternative | Price level | Sign of demand | Verdict (inference) |
|---|---|---|---|---|---|
| Songwriting assistant for makers (P5) | Get past a block, sketch fast; songwriters | Hookpad, Scaler, DAW | $5–15/month | 7k Hookpad users, 33k songs a month; 3k Aria users | **Keep**; crowded |
| Jingle workbench (P8) | Draft, version and demo for a client; trained makers | DAW with Synth V or ACE Studio, Suno Studio | $99 once to $30/month | Those tools exist; 26% use AI backing tracks. No jingle-specific demand | **Keep as hypothesis** |
| Teacher material (P7) | Show and assign a concept; music teachers | Hooktheory classroom, Teachers Pay Teachers songs | $4–10 per song pack (snippet); https://stan.store/lovelylittlemelodies/p/lovely-little-classroom-songs-lyric-book | Classroom posts on the Hooktheory forum | **Keep**; our one visible learner-payer group, though schools sell slowly |
| Personal gift songs | A birthday or wedding song; anyone | Songfinch (human), AI bots, Kwork | $200 base at Songfinch (2022, snippet); in Russia 0–500 ₽ DIY, from 1,000 ₽ human | Songfinch claims 375k songs (snippet); many Russian services. https://www.sostav.ru/blogs/287988/115936 | **Real demand, floor price** |
| Event and corporate songs | A song for a company event | Fiverr, event-song services | $49–2,500 (vendor listings, snippet) | Listings only | Weak; fold into gifts/P4 |
| Children's learning songs | Mnemonics, name songs; teachers, parents | Suno, SingMe-type apps | Small in-app fees | Teachers use Suno for mnemonics (Edutopia, snippet). https://edutopia.org/video/ai-tool-demo-music-generation-with-suno | Weak |
| Language learning through song | Practise a language; learners | LingoClip with real songs | $6.49/month, $39/year | 10M users claimed. https://apps.apple.com/ca/app/lingoclip/id1192698323 | **Drop**: demand is for real songs, not ours |
| AI-song quality checker (P6) | Catch wrong stress or unclear names; AI-song makers | Listen and regenerate | Unknown | Only pronunciation how-to guides | **Drop as product**; keep as an internal feature |
| Game and app music | Loops and themes; indie developers | Asset stores, generators | Not found | 36% of game workers use generative AI (not audio). https://gdconf.com/article/gdc-2026-state-of-the-game-industry-reveals-impact-of-layoffs-generative-ai-and-more/ | **Drop**: no sign for sung songs |
| Museum songs | A song for an exhibit | Commissioned composers | Not found | None found | **Drop** (no market evidence; this says nothing about any existing contact) |
| Choir or rehearsal tracks (added) | Learn a part | — | Not found | None found | **Drop** |

## How products are formulated

The "in a day" steps are my adaptation for one person.

**Jobs to be done** (Christensen et al., HBR 2016-09; only the intro was readable) https://hbr.org/2016/09/know-your-customers-jobs-to-be-done
- **Decides:** what progress a person is trying to make, and what they use now.
- **In a day:** interview 3 people about the last time they needed a song. Write "when…, I want…, so I can…".
- **Goes wrong:** jobs invented at a desk, or a feature list rewritten as jobs.

**Positioning** (April Dunford) https://www.aprildunford.com/post/a-quickstart-guide-to-positioning
- **Decides:** in this order, the alternatives, your unique capabilities, their value, who cares, and the market category.
- **In a day:** list what a customer would do if we did not exist (including nothing), then walk the chain.
- **Goes wrong:** treating any competitor as an alternative; assuming a new category is needed. With no customers yet, the result is a hypothesis.

**Opportunity solution tree** (Teresa Torres, 2023-12-06) https://www.producttalk.org/opportunity-solution-trees/
- **Decides:** which customer need to pursue, from outcome to needs to solutions to assumption tests.
- **In a day:** one outcome (for example, a visitor finishes their own 15 seconds), needs taken from interviews, 3 solutions for one need.
- **Goes wrong:** needs that are solutions in disguise, or a tree filled from imagination.

**Riskiest assumption test** (assumption mapping, David Bland, 2020-08-04) https://www.strategyzer.com/library/how-assumptions-mapping-can-focus-your-teams-on-running-experiments-that-matter
- **Decides:** what to test first: important and without evidence.
- **In a day:** plot A1'' to A13 on importance against evidence; write a pass or fail line for the top one.
- **Goes wrong:** testing what is easy (model quality) instead of what is critical (does anyone finish, does anyone pay).

**Mom Test** (Rob Fitzpatrick) https://mtlynch.io/book-reports/the-mom-test/
- **Decides:** whether a problem is real.
- **In a day:** 3–5 talks about their life, specific past events, and what they tried and spent. No pitch. End by asking for a commitment or another contact.
- **Goes wrong:** compliments and "would you use it" taken as data. The same review questions how to get a commitment without pitching.

**Concierge test** https://www.koji.so/visuals/concierge-mvp-mistakes-to-avoid (W, vendor)
- **Decides:** whether the result is worth having, before automating it.
- **In a day:** one hobby player, one real brief, pipeline run by hand, then a blind choice by someone who buys such work.
- **Goes wrong:** hiding the manual work, skipping the follow-up talk, testing the wrong people, refusing to kill the idea.

**Fake door** https://www.amplitude.com/explore/experiment/fake-door-testing
- **Decides:** whether anyone clicks for a feature.
- **In a day:** a "Make your own jingle" button after a lesson, an honest "not built yet" message, and a threshold set beforehand.
- **Goes wrong:** clicks are curiosity, not payment; it can cost trust. It needs traffic we may not have.

**Critiques of "free tool as funnel"**
- I found **no** first-hand Reforge or Verna critique; one Reforge URL returned 404.
- The usable warnings are the indie cases above (traffic from non-buyers) and the Crew counter-example (choose the audience to be the buyer).
- **In a day:** write who visits, who pays, and whether they are the same person. If not, name the path between them.

## Suggested next tests (inference)

- **A11 and A12 together:** the concierge jingle already in the strategy doc. Add a measure of whether the player finishes unprompted past the first step.
- **A1:** ask every playground tester, Mom Test style, when they last needed a short song for anything.
- **A13:** don't test it yet. It depends on A11 and A12.

## What I could not find

- Conversion from any free music-learning tool into a paid creation tool.
- A demographic split of theory-tool users, and anything on parents.
- How many theory learners ever need a jingle.
- What stops hobbyists writing.
- Completion rates for music creation tools or songwriting courses.
- The share of music or beat sellers who ever earned.
- Any effect of AI on audio gig demand.
- How often musicians ask "why did I study", or leave because of AI.
- Where a jingle maker's hours go.
- Reddit was not searched successfully. Many figures marked "snippet" need a direct check before they are quoted outside this project.
