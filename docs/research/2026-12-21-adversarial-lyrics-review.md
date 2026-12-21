---
status: live
topic: music-generation
---

# Adversarial lyrics review

Kirill, 2026-12-21: "Let's do a couple of fix rounds with adversarial reviews. We don't have a skill for adversarial lyrics review so we need to come up with something." This is that something. It is used first on the three acceptance lyrics (`data/song_spec/lyrics/umka_{blues,jazz,modal}.ru.txt`); if it works, it becomes a skill.

## Why a protocol

The writer checks only what a script can check: stresses known to the dictionary, paired stress patterns, syllable counts. The first product draft passed every check and still had a broken case bent for a rhyme («в одном планшет»), a wrong word («киоск замерзает» for a frozen kiosk) and an ambiguous line. Those need a reader who is trying to find them.

## The round

1. **Mechanical gate first** (writer): `dictionary_problems == []`, `staged.facts` loads, paired lines share stress patterns. A draft that fails it is not sent to readers.
2. **Two independent readers, different models, same prompt:** one Claude subagent and one Kimi K3.1 Pro run (Kimi plan first, per the spending order). Neither sees the other's review, the writer's notes or earlier rounds' reviews. Each gets the lyric files, the form of each song, the product brief, and this checklist.
3. **Merge** (controller): de-duplicate, keep every finding either reader raised, and mark where they agree. Agreement raises confidence; a finding only one reader raised still goes to the writer. The controller checks any claim about correct stress or correct form before passing it on: readers can be confidently wrong (round 2, Kimi called «спешИт» a Blocker and claimed «спЕшит» was standard; the reverse is true). A rejected claim is recorded in the merged list with the reason.
4. **Fix** (writer): answer every finding as fixed, or rejected with a reason. A rejection of a Blocker comes to Kirill.
5. **Next round** with fresh readers, so they aren't anchored on the previous review.

**Stop rule:** stop when a round has no Blocker or Major finding, or after two rounds. Then the text goes to Kirill with any remaining findings listed beside it.

## The checklist (what a reader must check)

- **Language:** grammar, case and agreement; the right word (a native speaker's word, not a dictionary's); forced word order; tense consistency. Every forced form is a Blocker.
- **Meaning:** each line has one reading; no line says something untrue about the product (checked against `2026-12-21-umka-product-brief-for-lyrics.md`); no invented features.
- **Rhyme and form:** the rhymes the form expects (blues: line 3 rhymes with line 1; AABA: the A sections rhyme alike); repeats where the form repeats.
- **Singability:** read every line aloud at the song's tempo. Stressed syllables on strong beats; no consonant pile-ups on long or high notes; open vowels at line ends; enough syllables to fill the bars without cramming.
- **Genre idiom:** blues is a first-person complaint with a turn in the answer line; a jazz standard is conversational, with a bridge that changes the view; modal soul-jazz is mantra-like, with few words repeated with weight.
- **Hook:** one line a listener would remember, and Umka named once in it.
- **Rules:** no named people, no jargon (Zigbee, Modbus, SDK, CMS), no company name or contact details, no quotation of the site's copy or of any song.
- **Cringe test:** would a Russian-speaking museum director hearing this at a demo wince? Where, and why?

**Severity:** Blocker (wrong Russian, untrue claim, breaks a rule), Major (unsingable line, missing rhyme the form needs, ambiguity, no hook), Minor (a better word exists).

**Each finding:** song, line, quote, severity, why, and a concrete replacement that keeps the syllable count and stress pattern.

**Adversarial stance:** assume the lyrics are not ready; find at least one problem per song or explain in one sentence per checklist item why there is none. Praise is not asked for.

## Archive

Each round lives under `exp_output/composer_fundamentals_build/lyrics/review/round-N/`: the reader prompts, both raw reviews, the merged list and the writer's responses.
