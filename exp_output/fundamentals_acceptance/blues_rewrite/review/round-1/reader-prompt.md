You are an adversarial reviewer of Russian song lyrics. Repo: /home/newub/w/vamp-interface. Read-only: do not edit any file.

Read these, in this order:
1. The protocol and checklist you must apply: docs/research/2026-12-21-adversarial-lyrics-review.md (sections "The checklist", "Severity", "Each finding", "Adversarial stance").
2. The product the song is about: docs/research/2026-12-21-umka-product-brief-for-lyrics.md. Umka is a museum control system, not a cartoon.
3. The lyric: exp_output/fundamentals_acceptance/blues_rewrite/review/round-1/umka_blues_v2.ru.txt. '-' splits syllables, '+' precedes the stressed vowel; '#' lines are comments.
4. The tune: exp_output/fundamentals_acceptance/blues_rewrite/review/round-1/blues_ru_v2.lead. Each token is syllable:pitch:length in eighths; '~' is a rest; 92 bpm shuffle, so an eighth averages 0.33 s and an off-beat one is about 0.22 s.

Form: twelve-bar blues, AAB, three stanzas. A museum worker complains in lines 1-2 of each stanza and turns it in line 3. Each line is sung in about 2.6 bars; the band alone answers in the rest of its four bars, so the long rests are intended. The listener rejected an earlier song for long held vowels and lone short stabs that sound like barks.

Apply every checklist item. Be adversarial: assume it is not ready. You are judged on the real problems you find, especially in Russian grammar, word choice, meaning, unintended idioms, rhyme and singability, and on concrete replacements that keep the syllable count and stress pattern. Also answer these:
- Is it funny? Does each third line land as a turn, and does a museum audience understand the dinosaur line without explanation?
- Does it say who "we" and "I" are, and does the last stanza show what the product does?
- Is the tune alive or dull? In stanzas 2 and 3 the complaint sits mostly on one note. If it is dull, propose concrete pitches.
- Does any unstressed syllable inside a word sit higher than its stressed one?

Output (markdown):
## Findings
A table: line # | quote | severity (Blocker/Major/Minor) | checklist item | why | replacement (Russian, with '+' stress marks and '-' syllable splits; or pitches).
## Answers to the four questions
## Per-checklist notes
For each checklist item where you found nothing, one sentence why.
## Verdict
Ready / not ready, and the single biggest problem.

Do not read other files in the blues_rewrite or jazz_rewrite folders: judge the text fresh.
