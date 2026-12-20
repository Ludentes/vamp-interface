# Review: scripts/music_spec/ace_lyrics.py (2026-12-20)

Scope: `scripts/music_spec/ace_lyrics.py`, `tests/music_spec/test_ace_lyrics.py`. Reference for plain mode:
`exp_output/ace_aas/scripts/run_generation.py:umka_lyrics`. Shipped tests: 17/17 pass.

Evidence: `probe_ace_lyrics.py` (output in `probe_ace_lyrics.out`) and `test_review_repro.py` (7 fail, 4 pass;
the failing ones assert the behaviour this review expects).

## Bottom line

No correctness bug hits any real lyric file. Plain mode gives the same text as `umka_lyrics` on all 8
`data/song_spec/lyrics/umka*.txt` files (v1, v2, v3, v3b, RU and EN). All three modes run on all of them
without raising, and every token in them matches `_TOKEN`. The index arithmetic in `mark_word` is right:
`i` is the position of '+' in the word without hyphens, which equals the position of the stressed vowel in
`plain`. That includes '+' straight after a hyphen (`по-+ют` -> `пою́т`, `на-+ут-ро` -> `нау́тро`) and
upper-case vowels (`+Ум-ка` -> `У́мка`). The findings below are edge cases plus one doc/measurement mismatch.

## Findings, by severity

### Medium: `only=set()` marks every word (ace_lyrics.py:59)
`keys = {...} if only else None`. An empty set is falsy, so it means "no filter" and every word is marked.
A caller that builds `only` from an empty problem-word list gets full acute or lengthen instead of plain.
Fix: `if only is not None`. Repro: `test_only_empty_set_marks_nothing`.

### Medium: English acute output is precomposed Latin letters, and it is unmeasured (ace_lyrics.py:12, :54)
NFC turns `e`+U+0301 into `é` (and á í ó ú ý, `Úmka`, `Chópin`, `rhýthm`), so in EN no U+0301 reaches ACE.
Instead the model sees ordinary Latin-1 letters (French/Spanish-looking BPE). The module docstring says acute is "U+0301
after the stressed vowel" and gives measured effects. The ace_stress tables (`results/tables_verified.md`) have EN acute
at n=1 (1/35 verified), so the EN acute effect has not been measured. The shipped test enforces this composition
(`muséum`), so it is intended, but the doc should say acute is measured for RU only and is precomposed in EN.
Alternatively, EN could default to plain. No precomposed Cyrillic vowel+acute exists, so RU really does
get U+0301 (checked).

### Low: tokens `_TOKEN` cannot match keep their syllable hyphens (ace_lyrics.py:63-64)
When the regex misses, the fallback strips only '+'; `umka_lyrics` strips '-' too. Probed misses:
`Ум-ка…Ум-ка` (no space around ellipsis), `до’-ма` (curly apostrophe U+2019 is not in the core class),
`сло-во/де-ло`, `1-2`, a trailing-hyphen word `сл+о-`, and a bare `-`. Each puts '-' into the ACE text and
breaks plain parity. A token that already contains U+0301 also misses, because `\w` does not match combining
marks. Fix: `tok.replace("+", "").replace("-", "")` in the fallback, or widen the core class
(`[\w+'’\-\u0301]`). None of the real files hit this. Repro: `test_unmatched_tokens_still_lose_syllable_hyphens`.

### Low: NFD input breaks the ё rule and lengthen (ace_lyrics.py:41-55)
`mark_word` indexes the raw string and normalises only the acute result. With decomposed ё (е+U+0308),
acute gives `е`+U+0301+U+0308 (an acute on ё, a double mark), and lengthen gives `снеё`. Acute normalises
the whole word to NFC but plain does not, so the same word can come out in different code points
depending on the mode. Fix: `core = unicodedata.normalize("NFC", core)` at the top of `mark_word` (or
normalise the whole text in `to_ace_lyrics`). All current files are NFC (checked). Repro:
`test_nfd_input_yo_gets_no_acute`.

### Low: `only` selector pitfalls (ace_lyrics.py:33-34, :59)
- `_key` does not remove U+0301, so `only={"замо́к"}` matches nothing.
- `only="замок"` (a str, not a set) is read as a set of single letters, so nothing is marked and no error is raised.
- The key of `+Um-ka's` is `umka's`, so `only={"umka"}` does not match it. A quote in the core (`'word'`
  -> core `word'`) is the same case.
Repro: `test_only_selector_ignores_acute_in_selector`, `test_only_rejects_bare_string`.

### Low: uneven validation (ace_lyrics.py:43-50)
- A polysyllable written without hyphens (`з+амок`) gets no mark, silently, because it counts as a monosyllable.
- '+' on a consonant raises only for polysyllables in non-plain modes (`за+-мок` raises; `м+г` does not), and
  never in plain. So one typo can make acute or lengthen fail on the whole file while plain works.
- Two '+' raise only in non-plain modes.
This is acceptable, but a lint pass that runs on the file (or reuses `lyrics.parse_lyrics`) would catch the
same typos in every mode.

### Low: lengthen on an upper-case vowel lower-cases the copy (ace_lyrics.py:55)
`ЗА-М+ОК` -> `ЗАМОоК`. Intended for `+Ум-ка` -> `Уумка`; for all-caps it gives mixed case. Rare.

### Info: em dashes are handled unevenly (inherited from the reference) (ace_lyrics.py:69)
A mid-line ` — ` becomes ` - `, but a dash at the end of a line stays `—`. The v3 files have this:
RU chorus `з+ал, —`, EN chorus `a-w+ake —`. This matches `umka_lyrics`, so parity holds. Just know that
ACE sees both forms.

### Info: whitespace and indentation differ from the reference on unusual input
`line.split()` collapses runs of spaces (the reference keeps them). A leading `  — ` stays `—` (the reference
gives `-`). An indented `#` or `[` line is treated as a comment or tag here, but as sung text by the
reference. No real file is affected.

## Test gaps (tests/music_spec/test_ace_lyrics.py)
- The parity test covers only v2 (:74-75). v3/v3b, the files that will actually be rendered now, are not covered.
  They pass (see `test_v3_files_plain_parity_and_all_modes_run`). Consider testing every
  `umka*.txt` and running all three modes on each.
- `pytest.skip` inside the loop (:77) skips EN too if the RU file is missing; use parametrisation instead.
- There are no tests for: `only=set()`, the regex-miss fallback, NFD input, '+' right after a hyphen
  (`по-+ют`, which is in v3), upper-case lengthen, line-final em dash, `"I'm"` / `Um-ka's` apostrophes in
  acute mode, or a '+' on a monosyllable in a line (only `mark_word("м+иг")` is tested).
- The test copies the reference cleaning instead of calling `umka_lyrics`, so it can drift from it. Acceptable
  (the reference lives in `exp_output` and is read-only), but say so in the test's docstring.
