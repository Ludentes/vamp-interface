---
status: live
topic: music-generation
---

# Jingle market research, 2026-12-23

Sources are saved in `/home/newub/w/vamp-interface/docs/research/sources/2026-12-23-product-strategy/`. Slugs starting `j-` are mine; failed fetches are in `fetch-log.jsonl`. Progress is in `/home/newub/w/vamp-interface/exp_output/product_strategy/progress-jingles.md`, updated in batches rather than after every question. Nothing is committed and no subagents were used.

**Evidence labels**
- **[F]** first-hand: the party's own page, terms, listing or order, saved.
- **[V]** vendor claim or interested party.
- **[W]** weak: secondary, or a search summary whose page I did not save.
- *Inference* marks my own reading.

## Headline

- A sung jingle is already cheap and fast: about $25-350 on Fiverr, $29-199 from AI-assisted shops, 1,500-7,000 ₽ from Russian studios, often in 1-3 days. "A third of the price and time" already exists against traditional studios.
- The closest rival to the planned maker-plus-machine service is already trading. It is one person in London: AI vocals, hand mixing, $149, 48 hours, no revision rounds (`j-aijinglemaker-custom`) [F].
- ElevenLabs music excludes radio, TV and film on every self-serve plan. Udio is unusable commercially per secondary reports.
- I found no evidence that buyers want reasons or explanations.

## Who needs a jingle, and for what

| Buyer and job | Evidence |
|---|---|
| Radio and internet radio: station IDs, sweepers | A real order with a full brief (`j-connecttg-order`, 2 Nov 2026) [F]; Russian studios' radio price lists (`j-rolikfm`, `j-zvuchok`) [F] |
| Local business: radio, streaming ads, social, phone hold, in store | Vendor pages (`j-aijinglemaker-custom`, `j-hookedjingles-cost`) [V] |
| Podcast and video intros | Fiverr reviews (`j-fiverr-blotner`) [F]; vc.ru calls podcasts the most frequent case (`j-vcru-jingle-12rub`) [V] |
| Internal company songs and anthems; events | Studio price lists (`j-hitnazakaz`, from 15,000 ₽ song, 30,000 ₽ anthem) [F] |
| Museums; app and product sounds | **Nothing found** |

- **Full jingle versus logo or bed:** the radio order asks for all three at once: a 6-10 s sung line, a 12-15 s version and a 2-3 s logo, plus instrumental and clean voice [F].
- **How often:** no data. One maker's page says a jingle is used "for as long as the business exists" [V]. *Inference:* a local business buys rarely; agencies and stations are the repeat buyers.
- **Who decides:** no data.

## Rivals and prices (seen 2026-12-23)

| Rival | Price | Turnaround | Rights | Evidence |
|---|---|---|---|---|
| Fiverr jingle sellers (search page says 1,512 services) | From US$10-85, one at US$350 | 1-7 days | Varies | `j-fiverr-gigs` [F] |
| Fiverr, one singer-writer (178 reviews, 4.9; 159 five-star, 18 one-star) | US$60 for a 10 s hook, 1 revision; reviews show US$100-400 orders | 2-10 days | Commercial; exclusive is extra | `j-fiverr-benski` [F] |
| Fiverr Pro composer (73 reviews, 5.0) | US$295, 30 s full band, 2 revisions | 7 days | Commercial | `j-fiverr-blotner` [F] |
| AI Jingle Maker (.com, London) | Sung from $29; business jingle $149; brand kit $499-999 | 24-48 h; kits 5 days | "Full commercial rights" | `j-aijinglemaker-custom` [F] |
| Hooked Jingles | $199 (:30 social), $999 full; pay only if you like it; free sung sample | "Usually same day" | Owned outright (their claim) | `j-hookedjingles-cost` [V] |
| ai-jingle-maker.pages.dev | 8 credits per jingle, 1 free run; money price not shown | Minutes | Not checked | `j-ai-jingle-maker-pagesdev` [F] |
| US studios and agencies | $395-750 studios, $499-5,000 agencies, $750-10,000 custom | 5 days to 4 weeks | Some limited to market or channel | A rival's comparison, `j-aijinglemaker-companies` [V] |
| Suno | Free: no commercial use. Pro $10/mo ($8 annual) with 20 downloads; Premier $30 ($24) with 60 | Minutes | Commercial only for downloaded output on paid plans | `j-suno-pricing`, `j-suno-terms` (effective 3 Sep 2026) [F] |
| ElevenLabs Music | $6, $22, $99/mo and up | Minutes | **No film, TV, radio or studio games below Enterprise Music** | `j-eleven-music-terms` (9 Oct 2026) [F] |
| Udio | n/a | n/a | Downloads off since Oct 2025; personal use only | [W]; its terms page saved as almost empty text |
| Russian studios | 1,500-3,500 ₽ (Zvuchok); vocal jingle from 7,000 ₽ (Rolik.fm); from 7,500 ₽ with 2 revision rounds (Hitnazakaz); from 20,000 ₽ (Rooom); Фабрика Джинглов from 1,600 ₽ [W, fetch failed] | 1-3 days and up | Varies | [F] price lists |
| Songwriter (Russian AI service) | From 12 ₽ a track | About 3 minutes | "All tariffs commercial" | `j-vcru-jingle-12rub` [V] |

- **Freelance music orders in Russia:** 63 orders with "music", "arrangement" or "song" in the title over 26 Sep to 23 Oct 2026 had a median budget of 3,000 ₽; a quarter were under 500 ₽ (`j-flaks-orders`) [V, aggregator]. This is not jingle-only.
- **Dedicated AI tools, user complaints:** I found none specific to jingle tools. Trustpilot refused the fetch. Search summaries say Suno complaints are mostly billing, with some mispronunciation [W].

## What buyers ask for

- **Real brief** (`j-connecttg-order`, 10,000-30,000 ₽, up to 10 days, two revisions) [F]:
  - «Голос должен быть живым, не синтезированным. Ударение в слове «Черешня» — на второй слог.»
  - It also asks for 48 kHz WAV, broadcast loudness, no silence at the ends, and perpetual rights for air and social.
- **Seller's intake form:** "Send your brand name and pronunciation… A short pronunciation recording helps with unusual names." (`j-fiverr-benski`) [F]
- **Reviews** [F]:
  - "understood our brief exactly and delivered it quickly, even with an amendment"
  - "Super creative and fast"
  - "make your vision a reality"
  - A critical 4.3: "room for improvement in musicality, creativity, and sound quality"
- **Asked for:** a clear name with the right stress, several lengths, speed, amendments, rights, sometimes a live voice.
- **Not seen:** any request for explanations or for learning how it was made. The sample is small: one brief and two sellers' reviews.

## Do sung jingles work, or are they declining?

**For**
- System1, shown at Cannes in June 2026: 1,250+ Effie-entered campaigns, 2007-2023. Sonic devices ranked first and jingles third among brand assets (`j-minimba-ritson`, `j-lbb-ritson`).
  - Funding and interest: System1 sells ad testing; radio industry bodies (Radiocentre, RAB, Commercial Radio and Audio) collaborated; the presenter sells marketing courses.
  - These are large award-entered brands, not local shops, and the data is correlational.
- The multipliers of 2.3× (sonic devices) and 1.9× (jingles) over a visual logo appear only in MassiveMusic's retelling (`j-massivemusic-jingles`), and MassiveMusic is a sonic branding agency [W].

**Against**
- US national TV: jingles in 153 of 1,279 ads in 1998 and 8 of 306 in 2011. This is a 4A's count reported by The Atlantic in 2016 (`j-wiki-jingle`) [W, old].
- SiriusXM (sells audio ads): jingles "have fallen out of favor" and "the sonic logo has risen to claim the top spot", while saying jingles still work (`j-siriusxm-jingles`) [V].
- The often-quoted Ipsos "8.53×" figure is about sonic cues in general, not sung jingles (`j-yougov-sonic`) [W]. The Ipsos original returned 404.

*Inference:* the evidence supports consistent audio assets used for years. It does not show that a local business's new sung jingle works.

## Rights (for A5)

**AI services:** see the table.
- Suno assigns output to Pro and Premier users but says copyright may not vest; free-tier output is non-commercial (`j-suno-terms`, `j-suno-help-commercial`) [F].
- Its terms do not mention radio.
- *Inference:* our ACE chain needs its own licence check, which I did not do.

**EU**
- AI Act Article 50 has applied since 2 Aug 2026. Providers of systems that generate synthetic audio must mark output machine-readably (`j-aiact-art50`) [F-grade text, unofficial mirror].
- Systems already on the market before that date have until 2 Dec 2026, now passed (`j-usercentrics-omnibus`) [V]. *Inference:* if we ship a generator, we are probably a provider with a marking duty.
- Deployers must disclose "deep fakes", meaning content resembling existing people or events. *Inference:* an invented synthetic singer is probably not one.
- GEMA v Suno, Munich, 31 Jul 2026: training and outputs infringed six works; appealable, not final (`j-juve-gema-suno`; finality [W]). *Inference:* German risk attaches to the model operator and to outputs that reproduce known songs.

**US**
- Copyright Office Part 2 (Jan 2025, `j-usco-part2`): prompts alone do not give authorship; human selection, arrangement and modification can be protected [F].
- Supreme Court denied Thaler on 2 Mar 2026 [W].
- ASCAP, BMI and SOCAN (28 Oct 2025) register partly AI works, not wholly AI ones [W; all three fetches failed].
- A Pennsylvania law on AI voices in commercials is reported to take effect in December 2026 [W; fetch refused with 429]. Check this before any US ad work.
- iHeart has a voluntary ban on synthetic music in its audio (`j-radioaitracker`) [W]. I did not establish whether it covers advertisers' jingles.

**Russia**
- Federal law 243-ФЗ, signed 26 Jul 2026: AI marking for audio and visuals starts 1 Mar 2027; authors are not obliged to mark and there is no specific fine (`j-sostav-243fz`) [W, blog; I did not verify the official text].
- No official RAO position on AI music found. Its site carries news that Japan's society will not manage wholly AI works (`j-rao-japan`) [F for that fact only].
- The civil code ties authorship to a human [W].

**Platforms**
- YouTube requires creators to disclose AI music that is the main focus of a video (`j-youtube-altered`) [F]. That is upload disclosure, not an ad rule.
- TikTok is reported to require AI labels on ads; Meta and Google ad rules for ordinary commercial music are unclear [W]. The TikTok and Meta pages failed to fetch.

**PRS:** it is reported to have AI registration rules [W; policy fetch failed].

## Russian-language jingles

- **Prices:** see the table and `j-connecttg-order`. vc.ru puts a typical studio jingle at 30,000-150,000 ₽ and 2-3 weeks [V], far above the studio price lists.
- **AI Russian singing, against:** one long-time user says Suno gets Russian pronunciation wrong in 80% of songs over 18 months of his own statistics, so text always needs editing (`j-habr-1007818`) [W, one person].
- **Workarounds:** capitals to force stress (зАмок), always write Ё; stresses still slip at random (`j-habr-875340`) [W].
- **For:** a sponsored Habr piece says Suno sings Russian with correct stresses (`j-habr-1005396`) [V].
- **Demand volume:** no jingle-specific figure found.

## Added assumption A7: do let-down AI users go to a person?

**For**
- Fiverr has a whole shelf of "remake my Suno song" gigs (search page says 1,220 services), from US$10-200 (`j-fiverr-suno-song`) [F].
- A buyer's words: "A song I thought was completely ruined by AI guitars and sound effects was saved by her" (US$50-100, 2 weeks; `j-fiverr-remake-bella`, 62 reviews at 5.0) [F].
- Russian studios advertise the same: TINYAK from 35,000-40,000 ₽ to re-do an arrangement; Max Song much higher (`j-tinyak`, `j-maxsong`) [F]. Their advert shows supply, not sales.

**Against**
- These buyers are song makers with a track, not businesses wanting a jingle.
- Review counts on several remake gigs are tiny (2 and 7).
- I found **no account of a business that tried an AI jingle and then hired a person**.
- A HubSpot tester was positively surprised by Suno's jingle (`j-hubspot-ai-jingles`) [V].

**Verdict: unknown for jingle clients; supported only for hobby and artist songs.**

## A8: where a maker's time goes

- **Drafting is fast:** jingle and sync briefs can give 5 or 24 hours (`j-songtown-jingles`) [W].
- **Traditional station packages:** pre-production takes hours, singers need booking, and custom mixing takes several days (`j-jam-process`) [F, one large house].
- **AI-assisted maker:** he writes the hook, generates vocals, then edits, EQs, compresses and masters, calling that last part what "makes it sound expensive". He offers no revision rounds because takes are one-shot (`j-aijinglemaker-custom`) [F].
- **Revisions and waiting on feedback:** repeatedly mentioned, but only in search summaries [W].
- **Finding clients:** advice pages only.

**Verdict: unknown.** No time breakdown from any maker. *Inference:* the one-shot limit suggests controllable revision (change one line, keep the rest) is a real gap. Mixing is a large share that we do not obviously speed up. Ask 3-5 makers to time their last job.

## A10: what makers charge and earn, and has AI cut it?

**Price pressure**
- AI-assisted offers ($29-199, 12 ₽) sit far below studios ($395-10,000).
- A qualified Russian source says ordering from AI was cheaper than hiring performers [W].
- Freelance studies: postings in AI-exposed work fell about 24% (Teutloff et al. 2025), and a Brookings analysis found -2% contracts and -5% earnings monthly [both W, not saved; neither is about music].

**Against**
- Qiao, Rui and Xiong (arXiv 2312.04180) find creative jobs "mainly experience productivity-enhancing effects, at least for now" (`j-teutloff-arxiv`, misnamed slug) [F]. It is not music-specific and uses data from early in the generative AI period.
- Human sellers still charge US$100-400 per order with recent repeat buyers [F].
- A March 2026 survey of 821 people in the darkwave and industrial scene reportedly found 25.5% of musicians and composers with lost work or rate pressure, so most did not report it [W, niche].

**Earnings:** no reliable figure for jingle makers.

**Verdict: unknown** for jingle orders and income. The price floor has plainly dropped.

## Verdicts on A2, A3, A6

| Assumption | Verdict | Strongest for | Strongest against |
|---|---|---|---|
| **A2** clients badly served today | **Contradicted on price and speed; unknown on quality** | Radio brief demands a live voice and exact stress; ElevenLabs bars radio; reported Russian stress errors; one-shot takes mean no true revisions | Human jingles from US$60 in 2 days; AI-assisted $149 in 48 h; Russian studios from 1,500 ₽ in 1-3 days |
| **A3** they value control and reasons | **Control over the result: weakly supported. Reasons: no support** | Exact stress, version lengths, amendments, pronunciation recordings | Reviews praise speed and "understood the brief"; nobody asks why. A3' (makers want to keep decisions): **unknown**, no maker accounts |
| **A6** making one costs less than it is worth | **Unknown; compute looks cheap** | Sale prices $29-999 against generation at about $10 a month | Market floor $29 or 12 ₽; retries, human picking and mixing are unmeasured; a $149 rival already does this by hand |

## Not found

- Demand volume or buying frequency for jingles, in any market.
- Who inside a business decides.
- Anything on museums, app or product sounds.
- A recent independent study of sung jingles for small or local advertisers.
- Current figures on jingle prevalence after 2011.
- A maker's timed workflow or income.
- A business client's own account of being let down by AI.
- RAO's position, and collecting-society or radio rules specific to AI jingles in ads in the EU or Russia.
- Radiocentre or Clearcast guidance.
- Official texts of the Russian law and of Meta and TikTok ad rules.
- Whether Suno is usable and payable from Russia (not checked).
- The licence status of our own model chain (not checked).

## Suggested next test (inference)

The riskiest assumption now is that a maker with our tool can beat the existing $149, 48-hour service on something a client notices. The candidates are correct name stress (especially Russian) and real line-level revisions. Take one brief like the radio order above, make it both ways, and have someone who buys such work judge blind.
