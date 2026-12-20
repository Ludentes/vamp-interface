---
status: live
topic: music-generation
---

# ReLyMe as a second grader: not adopted; one rule kept (2026-12-20)

Plan item 2 of `2026-12-20-melody-grading-prior-art.md`. A subagent ported ReLyMe's scorer (Microsoft muzic
`relyme/score`, MIT, pinned 2b87396) to `scripts/music_spec/relyme_score.py` (tests `tests/music_spec/test_relyme.py`)
and ran it on every draft. Full report and data: `exp_output/song_spec/relyme/report.md`.

## Findings

- **Faithful port.** Same contour, pause and structure scores as the original on its own test file and on 9
  English drafts; strong/weak differs by up to 0.03, from a token-pairing bug in the original.
- **What it checks.** No stress rule at all. Contour by punctuation (`.` ends lower, `,`/`?` higher); function
  words off beats 0 and 2; the three most frequent content words on beats 0 or 2; a rest after punctuation and
  none inside a word; pitch/duration histograms and DTW between repeated parts. It needs only POS tags, so
  Russian runs with `ru_core_news_sm`.
- **No relation to Kirill's ratings.** Spearman over the 8 rated drafts: +0.36 (plain-tone pack), +0.28 (sung
  pack); against our scorer over 47 drafts +0.01. It rates the weak TeleMelody drafts like everything else
  (0.483 vs 0.484–0.511), where our scorer separates them (0.754 vs 0.83–0.90). The one strong number, DTW
  between parallel lines (−0.83 on the plain-tone pack), uses our own parallel-line labels and does not survive
  correction for the 100+ tests run.
- **Its rules conflict with ours and with Kirill.** It rejects held line ends that run into the next line (all
  13 disagreements, in the Claude drafts Kirill rated 5 and 4.5); it wants stressed function words (`EV-ery`,
  `КАЖ-дый`) off the beat; it wants unstressed syllables of keywords on the beat.

## Decision

Not a second grader and not a gate. Kept: the port as a per-line diagnostic, and its **rest-inside-a-word**
rule, now a per-line finding in `phrase_check.py` (`rests_inside_words`), the only rule that caught what ours
missed (yue2/en_s3 line 7, "a- / lerts"). Open: DTW between parallel lines as a repetition reward, to test against
the next rating round (with the literal_repeat/development conflict).
