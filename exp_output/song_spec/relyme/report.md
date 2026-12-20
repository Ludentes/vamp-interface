# ReLyMe port as a second grader: report

2026-12-20. Item 2 of the *Plan* in `docs/research/2026-12-20-melody-grading-prior-art.md`.

**Verdict: do not adopt ReLyMe's score as a second grader or gate.** Its overall score does not track Kirill's
ratings (Spearman +0.36 plain-tone pack, +0.28 sung pack, n = 8) and does not separate the weak TeleMelody
drafts from the rest, which our scorer does. Two of its rhythm rules contradict the stress marks we already
have. The one component with signal, melody distance between repeated lines (rho = -0.83 against the
plain-tone ratings), only measures repetition on lines our own scorer calls parallel. Keep the module as a
per-line diagnostic, mainly for the "rest inside a word" check and the repetition measure, and use neither
as a gate.

## What ReLyMe does

Source: Microsoft muzic `relyme/` (MIT). The sparse checkout at `~/w/telemelody/muzic` now also holds
`relyme/`, pinned at commit `2b8739671ba06f819f31f568b8a79da581aaf6f9` (the commit already checked out;
nothing was modified). Paper: Zhang et al., ACM MM 2022, arXiv:2207.05688. The paper's local text is at
`docs/research/sources/2026-12-20-melody-eval-prior-art/text/relyme-2022.txt`. The ten source files I read
are archived at that SHA in `docs/research/sources/2026-12-20-relyme-port/`; their raw and text copies are
git-ignored.

ReLyMe uses its rules as rewards during decoding. The repo also ships an objective scorer,
`relyme/score/score_en.py`, and that scorer is what I ported. **The English scorer has no stress rule.** The
paper's tone rules (pitch shape, tone-pair transitions) are for Chinese only. For English, sect. 3.1 says
"we only consider the pitch contour relationship". The paper says keywords and stressed syllables belong on
strong beats, but the English code implements only keywords, chosen by part of speech and frequency.

| Group (weight) | Rule | Code | Scoring |
|---|---|---|---|
| Pitch (0.5) | Contour | score_en.py:11-48 | A sentence ending in `.` must end lower than its first note; one ending in `,` or `?` must end higher. Score = hits / sentences. The first word is never checked. |
| Rhythm (0.2) = 0.3 sw + 0.7 ps | sw: aux | score_en.py:53-58 | Syllable of an ADP/AUX/CONJ/CCONJ/DET word (spaCy) on beat 0 or 2 of 4/4 is a miss (`WEAK_BEAT=[1,3]`, beat = `(start // 480) % 4`, so the whole beat counts, offbeats included). |
| | sw: key | score_en.py:60-65; word_utils_en.py:32-46, 106-131 | Keywords are the 3 most frequent non-stop-word NOUN/ADJ/PROPN tokens in the lyric. Every syllable of a keyword on beat 1 or 3 is a miss. sw = 0.5 aux + 0.5 key, each = 1 - misses / notes. |
| | ps: mr ("missed rests") | score_en.py:82-99 | Each word ending in `,` `.` `?` must be followed by a rest (any gap). The last word is always credited. Score = credited / sentences. The paper also accepts a long note (sect. 3.2.2); the code does not. |
| | ps: bp ("broken phrases") | score_en.py:101-120 | A word-internal syllable preceded by a gap of half a beat or more is a miss. ps = 0.5 mr + 0.5 bp. |
| Structure (0.3) = 0.25 PD + 0.25 DD - 0.5 MD | PD, DD, MD | score_en.py:134-165; midi_adjust.py:426-495; pd_dd.py; md.py | Phrases (split at `.` and `,`) carry labels from a hand-made `.strct` file. Part 1 runs up to the first repeated label, and each label of part 1 is paired with its first occurrence after that. PD is the pitch-histogram overlap (pitch folded into C4–B5), DD the per-word duration-histogram overlap, MD the DTW distance between the mean-centred pitch sequences sampled at the shortest note length. |
| | overall | score_en.py:194-195 | 0.5 pitch + 0.2 rhythm + 0.3 structure (score_config.py:3). |

## The port

`scripts/music_spec/relyme_score.py` is a reimplementation, not a copy. Every rule cites the original's
`file:line`. The core works on a neutral song record (`RSong`: words, syllables, notes in 480-tick quarters,
phrase labels). An adapter builds that record from our draft format: `load_draft` plus the lyric file, read
a second time to recover the punctuation that `lyrics.py` strips.

CLI: `python -m scripts.music_spec.relyme_score <abc...> --out <json> [--line-end section|comma|period|none] [--no-lines]`.
It prints a table of every rule score per draft, then each draft's violations per lyric line. spaCy and its
models are needed, so run it through `exp_output/song_spec/relyme/probes/run_relyme.sh`, which wraps
`uv run --with spacy` with the `en_core_web_sm` and `ru_core_news_sm` 3.8.0 wheels.

### Adaptations, and why

1. **Unit.** ReLyMe zips per-note beat positions with per-syllable masks, which assumes one note per
   syllable. The port scores each syllable by its first note, so melismas cannot shift the masks.
2. **Beat grid.** ReLyMe assumes 4/4 counted from tick 0. The port counts beats inside each bar of the draft,
   in that bar's own meter (`Spec.beat_length`). A beat is strong when it is beat 0, or the middle beat of an
   even bar of four or more beats. In 4/4 this gives exactly ReLyMe's beats 0 and 2. In 3/4 only beat 0 is
   strong, where ReLyMe's 4/4 grid would also call beat 2 strong. Our drafts use 4/4, 3/4, 2/4, 6/8, 9/8, 3/8,
   7/8 and 5/8. Like ReLyMe, the port counts a note anywhere inside a strong beat as strong. Variant
   `aux_on_beat` / `key_on_beat` counts only notes that start exactly on the beat.
3. **Sentence marks.** ReLyMe uses the lyric's own `,` `.` `?`. Our English lyric has no line-final
   punctuation, and ReLyMe's data kept every mark. The port maps `!` and `…` to `.`, and `;` and `:` to `,`,
   and ignores quotes and dashes. A line without a final mark gets one from `--line-end`: the default
   `section` uses `.` at the end of a section and `,` elsewhere; `comma`, `period` and `none` are the
   alternatives. The Russian lyric is fully punctuated, so the mode changes almost nothing there.
4. **POS alignment.** ReLyMe zips spaCy tokens with words. Contractions (`dasha's`, `I'm`) and punctuation
   tokens shift every later mask (`word_utils_en.py:100`). The port aligns tokens to words by character
   offset. A Russian vowel-less preposition merged into the next word (`в такт`) takes the content word's tag.
5. **Keywords.** ReLyMe finds keywords with `str.replace`, which matches substrings and misses a keyword
   followed by punctuation (`night,`). The port matches whole tokens. Keywords stay surface forms, as in
   ReLyMe, so Russian inflections count separately (`залах` and `зал` are different words).
6. **`sents2words` bug.** `idx < len(sents)-2` should be `-1`: the code mis-splits a final two-syllable
   word. The port reads word boundaries from our lyric file instead.
7. **Structure labels.** ReLyMe reads one label per punctuation phrase from a hand-made `.strct` file. We have
   none, and our drafts never repeat a section. The port's phrases are lyric lines, and lines that invite the
   same melody share a label: `score_spec.parallel_lines`, which needs syllable counts within one and stress
   patterns agreeing on at least 75 % of positions, joined into components. Without a repeated label,
   structure is `None` (ReLyMe crashes there). **Structure is therefore not independent of our scorer.**
8. **Division by zero.** With no word-internal syllables, bp = 1.0 (ReLyMe raises ZeroDivisionError).
9. **Russian.** Nothing language-specific is needed beyond a POS tagger (`ru_core_news_sm`, same tag set,
   Russian stop list), punctuation, and word and syllable boundaries from our lyric file. The English rule
   set runs unchanged. UD tags Russian possessives and quantifiers (`каждый`, `мой`) as DET, so they count
   as function words.

Reported alongside the faithful score, but **not part of it**:
- `overall_no_struct` = (0.5 pitch + 0.2 rhythm) / 0.7. Every draft has it, whether or not structure exists.
- `key_stressed_only`: only the stressed syllable of a keyword must be strong.
- `mr_rest_or_long_note`: the paper's wording, where a rest or a final note of at least one beat counts.
- `aux_on_beat` and `key_on_beat`: see adaptation 2.

### Fidelity check against the original code

`probes/original_vs_port.py` runs the original `score_en` functions under Python 3.11 (the `dtw` package
imports `imp`, which 3.12 removed), from a scratch dir.
- **ReLyMe's own fixture** (`testmid/en/tele-en`, "come together / right now / over me" ×2): contour 0.5,
  ps 0.75, PD 1.0, DD 1.0, MD 0.0 match exactly. sw is 0.972 in the original and 1.0 in the port, all of it
  from the token-zip bug (adaptation 4): the original's aux mask flags a syllable of the wrong word.
  Output: `original_vs_port_fixture.json`.
- **Nine melisma-free English drafts**, exported to the original's `.mid` / `.syl` / `.strct` input: contour
  and ps are **identical on all nine**. sw differs by -0.01 to +0.03, from the misaligned aux and keyword
  masks (29 aux and 7 keyword syllables differ per draft, because every draft sings the same text). Output:
  `original_vs_port_drafts.json`.

## Results

Inputs: the 58 drafts in `drafts.txt`, a snapshot. Another session was adding `staged/` drafts during this
run. 49 score; the 9 YuE2 Russian drafts whose sidecar does not align fail, the same drafts that fail our
G1 gate. Outputs: `relyme_{section,comma,period}.{json,txt}`, `score_spec_all.json`, and `compare.json` /
`compare.txt` from `probes/compare.py`.

### Against Kirill's ratings (Spearman, n = 8 per pack)

The same eight drafts (4 EN, 4 RU) were rated twice. The *plain* pack is plain-tone previews of the spec
(`listening/winners-2026-12-20`), the *sung* pack YuE2 renders (`winners-sung-2026-12-20`); the mapping is
in `listening/_keys/`. All 8 drafts were checked against the sha256 in the keys and are unchanged.

| Measure | plain rho (p) | sung rho (p) |
|---|---|---|
| ReLyMe overall (section) | +0.36 (0.38) | +0.28 (0.51) |
| ReLyMe overall_no_struct (section) | -0.28 (0.50) | +0.14 (0.73) |
| ReLyMe overall_no_struct (period) | +0.20 (0.64) | +0.57 (0.14) |
| contour (section / period) | -0.16 / +0.31 | +0.07 / +0.48 |
| sw | +0.28 | +0.05 |
| mr (rest after every mark) | -0.15 | -0.04 |
| mr_rest_or_long_note (paper variant) | -0.24 | -0.68 (0.06) |
| bp | +0.51 | -0.25 |
| key / key_stressed_only | -0.29 / -0.46 | -0.56 / -0.56 |
| **MD** (lower = repeated lines closer) | **-0.83 (0.011)** | -0.53 (0.18) |
| structure (0.25 PD + 0.25 DD - 0.5 MD) | +0.77 (0.027) | +0.42 (0.30) |
| score_spec mean of 4 groups, for reference | +0.32 (0.44) | -0.40 (0.33) |
| score_spec text | +0.01 | -0.33 |

**Caution.** n = 8. Two packs × three line-end modes × 18 measures is over 100 tests, so several p < 0.05
are expected by chance, and MD's p = 0.011 does not survive a Bonferroni correction. The packs disagree
with each other; yue2/en_s3, for example, got 3 plain and 4.5 sung. MD only exists through our own
parallel-line labels (adaptation 7). It fits the earlier n = 8 finding that repetition correlated positively
with the ratings, but it adds no independent evidence for ReLyMe.

The eight rated drafts (section mode; `ours` = score_spec mean of the four groups):

| Draft | plain | sung | contour | sw | mr | bp | MD | overall | no_struct | no_struct (period) | ours |
|---|---|---|---|---|---|---|---|---|---|---|---|
| claude/en_A | 5.0 | 4.0 | 0.33 | 0.90 | 0.07 | 1.00 | 1.96 | 0.09 | 0.42 | 0.66 | 0.93 |
| claude/ru_A | 4.5 | 3.0 | 0.31 | 0.98 | 0.44 | 1.00 | 1.96 | 0.10 | 0.45 | 0.45 | 0.90 |
| kimi/en_C | 3.0 | 3.0 | 0.33 | 0.87 | 0.87 | 1.00 | 2.15 | 0.13 | 0.50 | 0.45 | 0.91 |
| kimi/ru_A | 4.5 | 3.5 | 0.44 | 0.96 | 0.88 | 1.00 | 1.82 | 0.25 | 0.58 | 0.58 | 0.88 |
| yue2/en_s3 | 3.0 | 4.5 | 0.40 | 0.94 | 0.60 | 0.95 | 2.23 | 0.10 | 0.52 | 0.71 | 0.83 |
| yue2/en_s5 | 5.0 | 4.6 | 0.33 | 0.95 | 0.80 | 1.00 | 0.67 | 0.36 | 0.50 | 0.60 | 0.88 |
| yue2/ru_s2 | 4.0 | 3.5 | 0.25 | 0.97 | 0.62 | 1.00 | 2.76 | -0.03 | 0.42 | 0.42 | 0.85 |
| yue2/ru_s5 | 5.0 | 4.9 | 0.31 | 0.97 | 0.69 | 1.00 | 1.67 | 0.14 | 0.48 | 0.48 | 0.88 |

### Against our scorer (47 drafts that pass our gates)

The two scorers are essentially unrelated. ReLyMe `overall_no_struct` against our mean has rho = +0.01;
`overall` against it, +0.03. The strongest pairings are rhythm-to-rhythm: ReLyMe mr against our rhythm group
+0.43, ps +0.39, and sw against our rhythm group -0.43. ReLyMe structure against our melody group gives
+0.43, expected since both read the same parallel lines. sw against our stress_fit is -0.23, and against
downbeat_function -0.22: **its strong/weak rule points against our stress rule.**

**Known-group check.** TeleMelody's drafts scored below every rated draft in the earlier spike. Our scorer
agrees: mean 0.754 against 0.83–0.90 for the other sources. ReLyMe does not: overall_no_struct 0.483, against
0.484–0.511 for the others in section mode and 0.50–0.57 in period mode. ReLyMe's own systems were tuned on
these rules, so TeleMelody passing them is no surprise. The rules are a floor that TeleMelody already
clears, not a quality measure.

### Where the two disagree, per line

The full table is in `compare.json` → `lines_rated`.

- **Line ends.** Over the 64 lines of the rated drafts, our `line_ends` rule (a rest of at least a sixteenth,
  or a final note of at least one beat) and ReLyMe's mr (a rest after the mark) agree on 51 and disagree on
  13. Every one of the 13 is a line our rule accepts and ReLyMe rejects. All are in the two Claude drafts,
  which hold the last note up to the next line with no gap: claude/en_A L1–L7 ("…softly glow" held two
  beats, then "Every" straight after) and claude/ru_A L1–3, L5–7 ("…горят" held). These two drafts were
  rated 5 and 4.5 in the plain pack, and ReLyMe gives en_A the lowest mr of all drafts (0.07). The paper's
  wording (a rest or a long note) would accept them, as ours does.
- **Function words with lexical stress.** Over all drafts, 47 of 267 English aux-on-strong misses and 20 of
  74 Russian ones fall on lexically stressed syllables: `EV-ery` (DET, 34 times), `КАЖ-дый` (DET, 20), `up`
  in "wake up" (ADP, 13). Our scorer wants those syllables on strong beats; ReLyMe wants them off.
  Example: kimi/en_C L2 "**Ev**-ery heartbeat", flagged `aux_on_strong[ev, ery]`.
- **Keyword syllables.** ReLyMe wants every syllable of a keyword on beat 0 or 2. Of the misses, 13 of 63
  in English and 25 of 51 in Russian are unstressed syllables of polysyllabic keywords, which belong on a
  weak beat. Examples: `za-LAH` in "в тёмных за-лах" (claude/ru_A L1, flagged `key_on_weak[за, лах]`) and
  `Da-sha's` (yue2/en_s3 L3, `key_on_weak[da, shas]`). The stress-aware variant removes these.
- **Contour by punctuation.** In section mode most lines fail: a `,` line must end higher than it began, and
  sung lines usually fall. claude/en_A fails all eight lines. ReLyMe's own systems score contour 0.20–0.40
  on English (paper, table 2), so the rule is hard to meet even for its authors' data. Period mode lifts the
  English drafts (claude/en_A 0.33 → 0.66) and correlates better with the sung ratings (+0.48), but that
  only reflects how the missing punctuation is filled in.
- **Rest inside a word (bp).** The one rule that flags things our scorer does not. It fires rarely (bp ≥ 0.89
  everywhere), for example yue2/en_s3 L7 "a- / lerts" with a rest between the syllables. Our scorer has no
  such check.

## Verdict on adopting it as a second grader

No, for four reasons:
1. No relation to the ratings on either pack, except through structure, and structure borrows our
   parallel-line definition.
2. It does not separate TeleMelody's weak drafts from the rest; our scorer does.
3. Two of its rules contradict the lexical-stress information we already have (function-class words that
   carry stress, unstressed keyword syllables), and the contour rule depends on punctuation our English
   lyric does not have.
4. The faithful mr rule penalises held line-end notes, which Kirill did not object to.

Keep:
- **bp**, a rest inside a word, as a hard per-line check for the repair loop (plan item 3). It is cheap and
  language-neutral, and our scorer misses it.
- **MD between parallel lines** as a candidate *positive* repetition feature in our scorer. This is the
  conflict described in *One direct conflict with our scorer* of the prior-art doc. It needs more ratings
  before it gates anything.
- The per-line violation output, as material for repair prompts (`key_stressed_only` and `aux_on_beat`
  variants, not the faithful rules).

## Next steps

1. Fold a "rest inside a word" check into the per-line findings of `phrase_check.py` or `score_spec.py`
   (a new rule; not done here because existing scripts were out of scope).
2. Test MD or PD/DD between parallel lines as a repetition reward in our scorer, against the next rating
   round, together with the literal_repeat / development conflict.
3. If contour-by-punctuation is wanted at all, settle the lyric convention first: add line-final punctuation
   to `umka.en.txt`, or adopt TeleMelody's mapping of `.` to a full cadence and `,` to a half cadence on the
   harmony side instead of the melody's end pitch.
4. More ratings, per line and pairwise (plan item 7), before reading anything into n = 8 correlations.

## Files

- Port: `scripts/music_spec/relyme_score.py`. Tests: `tests/music_spec/test_relyme.py` (21 tests; suite 81
  passed).
- Archive `exp_output/song_spec/relyme/`: `progress.md`, this `report.md`, `drafts.txt`,
  `relyme_{section,comma,period}.{json,txt,stderr}`, `score_spec_all.{json,txt}`, `compare.{json,txt}`,
  `rule_conflicts.json`, `original_vs_port_{fixture,drafts}.json`.
- Probes in `exp_output/song_spec/relyme/probes/`: `run_relyme.sh`, `compare.py`, `original_vs_port.py`,
  `rule_conflicts.py`.
- Source archive: `docs/research/sources/2026-12-20-relyme-port/` (cards and fetch log tracked; raw and text
  ignored).
