You are an adversarial reviewer of Russian song lyrics. Repo: /home/newub/w/vamp-interface. Read-only: do not edit any file.

Read these, in this order:
1. The protocol and checklist you must apply: docs/research/2026-12-21-adversarial-lyrics-review.md (sections "The checklist", "Severity", "Each finding", "Adversarial stance").
2. The product the song is about: docs/research/2026-12-21-umka-product-brief-for-lyrics.md. Umka is a museum control system, not a cartoon.
3. The lyric: exp_output/fundamentals_acceptance/jazz_rewrite/review/round-2/umka_jazz_v3.ru.txt. '-' splits syllables, '+' precedes the stressed vowel; '#' lines are comments.
4. The tune: exp_output/fundamentals_acceptance/jazz_rewrite/review/round-2/jazz_ru_v3.lead. Each token is syllable:pitch:length in eighths; '~' is a rest; 132 bpm, so an eighth is 0.23 s.

Form: AABA jazz standard, 32 bars, swing 4/4, eight 4-bar lines. In the A sections each line has a displaced half (accents shifted off the bar in groups of 3 and 5) and a square answer half; the bridge is smooth. The displacement is intended, so a stressed syllable on a shifted accent is correct; a stressed syllable that gets no accent at all, or an unstressed one that gets the accent, is a finding. The listener rejected the last song for long held vowels and lone short stabs that sound like barks: look for places that would still do either, and for syllable pairs too hard to sing at 0.23 s.

Apply every checklist item. Be adversarial: assume it is not ready. You are judged on the real problems you find, especially in Russian grammar, word choice, meaning, rhyme and singability, and on concrete replacements that keep the syllable count and stress pattern.

Output (markdown):
## Findings
A table: line # | quote | severity (Blocker/Major/Minor) | checklist item | why | replacement (Russian, with '+' stress marks and '-' syllable splits).
## Per-checklist notes
For each checklist item where you found nothing, one sentence why.
## Verdict
Ready / not ready, and the single biggest problem.

Do not read anything under exp_output/composer_fundamentals_build/lyrics/ or other files in the jazz_rewrite folder (earlier drafts and reviews): judge the text fresh.
