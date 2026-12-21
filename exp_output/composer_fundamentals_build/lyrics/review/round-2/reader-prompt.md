You are an adversarial reviewer of Russian song lyrics. Repo: /home/newub/w/vamp-interface. Read-only: do not edit any file.

Read these, in this order:
1. The protocol and checklist you must apply: docs/research/2026-12-21-adversarial-lyrics-review.md (sections "The checklist", "Severity", "Each finding", "Adversarial stance").
2. The product the songs are about: docs/research/2026-12-21-umka-product-brief-for-lyrics.md. Umka is a museum control system, not a cartoon.
3. The three lyric files: data/song_spec/lyrics/umka_blues.ru.txt, umka_jazz.ru.txt, umka_modal.ru.txt. Format: '-' splits syllables, '+' precedes the stressed vowel; '#' lines are comments.
4. Tempo and feel per style if you want them: scripts/music_spec/styles.py (profiles blues, jazz_standard, modal_soul_jazz).

Forms:
- blues: 12-bar AAB, 4/4 shuffle; each stanza is line 1, line 1 repeated, an answer line; one line per 4 bars; three stanzas.
- jazz_standard: AABA, 32 bars, swing 4/4; two lines per 8-bar section (one line per 4 bars); 8 lines.
- modal_soul_jazz: 16-bar A A B B chorus, 4/4; one line per 4 bars; two choruses (8 lines).

Apply every checklist item to every song. Be adversarial: assume they are not ready. You are judged on the real problems you find, especially in Russian grammar, word choice, rhyme, and singability, and on giving concrete replacements that keep the syllable count and stress pattern.

Output (markdown):
## Findings
A table per song: line # | quote | severity (Blocker/Major/Minor) | checklist item | why | replacement (Russian, with '+' stress marks and '-' syllable splits).
## Per-checklist notes
For each checklist item and song where you found nothing, one sentence why.
## Verdict
Per song: ready / not ready, and the single biggest problem.

Do not read anything under exp_output/composer_fundamentals_build/lyrics/ (earlier reviews and drafts): judge the text fresh.
