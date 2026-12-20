# Song-spec scorer: manual verification

Checks that the scorer, the author-draft formatter and the YuE2 path behave as the
comparison doc (`docs/research/2026-12-20-song-spec-drafting-comparison.md`) says.
Run from the repo root. Every step says what you should see.

## Before you start

- `uv` installed. No GPU is needed except for the YuE2 steps.
- For the YuE2 steps: local ComfyUI with the YuE2 nodes and the int8 checkpoint
  (`yue2_3b_int8_convrot.safetensors`), listening on port 8190.

## Automated tests

```bash
uv run --no-project --with pytest --with pronouncing --with numpy --with librosa --with music21 python -I -m pytest tests/music_spec -q
```

Expect `46 passed` (or more).

## Happy path: score the reference

```bash
uv run --no-project --with pronouncing python -m scripts.music_spec.score_spec data/song_spec/reference/silent_night.abc --out /tmp/sn.json
```

Expect `pass=True`, text 1.00, harmony near 1.00. Silent Night is the calibration
song: if it fails a gate, the scorer is broken.

## Happy path: an author draft end to end

```bash
python3 -m scripts.music_spec.compose data/song_spec/drafts/claude/en_A.lead
git diff --stat data/song_spec/drafts/claude/
uv run --no-project --with pronouncing python -m scripts.music_spec.score_spec data/song_spec/drafts/claude/en_A.abc --out /tmp/en_A.json
```

Expect no diff (the committed `.abc` and `.lyrics.json` are exactly what `compose`
writes) and `en_A pass=True text=1.00 melody=0.90 rhythm=0.88 harmony=0.94`.

## Edge case: a lost syllable must fail G1

```bash
cp data/song_spec/drafts/claude/en_A.lead /tmp/bad.lead
sed -i 's/ the:C5:0.5 dark/ dark/' /tmp/bad.lead
sed -i 's#^lyrics: .*#lyrics: data/song_spec/lyrics/umka.en.txt#' /tmp/bad.lead
python3 -m scripts.music_spec.compose /tmp/bad.lead
uv run --no-project --with pronouncing python -m scripts.music_spec.score_spec /tmp/bad.abc --out /tmp/bad.json
```

Expect `pass=False` with `G1_lyrics: 87 syllables sung, 88 in the lyrics`.

## Edge case: a wrong syllable split inside a word still passes

In a copy of `ru_A.lead`, `сер:C5:1.5 дце:Bb4:0.5` and `серд:C5:1.5 це:Bb4:0.5` must
both pass G1 (the word and its syllable count are what is checked).

## Edge case: an out-of-range draft is transposed, not failed

Score any YuE2 draft, e.g. `data/song_spec/drafts/yue2/en_s2.abc`. Expect `pass=True`
and `"transpose_to_range": -3` in the JSON output.

## Edge case: YuE2 RU draft with the wrong note count

```bash
uv run --no-project --with pronouncing python -m scripts.music_spec.align data/song_spec/drafts/yue2/ru_s1.abc data/song_spec/lyrics/umka.ru.txt
```

Expect `no alignment: 90 notes for 94 syllables`, and the scorer fails `ru_s1` on G1.

## Round trip: YuE2 generation

With ComfyUI on 8190:

```bash
uv run --no-project python -m scripts.music_spec.yue2_draft --lang en --seeds 1
```

Expect `en_s1: success` in about 4 s (25 s if the model loads), and the file
`data/song_spec/drafts/yue2/en_s1.abc` unchanged in `git diff` (same seed, same
checkpoint: same draft). If it differs, record the ComfyUI version; the pins are in
`data/song_spec/drafts/yue2/PINS.txt`.

## Comparison and listening

```bash
D=data/song_spec/drafts; R=exp_output/song_spec
uv run --no-project --with pronouncing python -m scripts.music_spec.compare --pool claude=$R/claude_en.json,$R/claude_ru.json --pool yue2_n16=$R/yue2_en_n16.json,$R/yue2_ru_n16.json --drafts claude=$D/claude --drafts yue2_n16=$D/yue2 --out /tmp/cmp.json
uv run --no-project --with numpy python -m scripts.music_spec.render_preview $D/claude/en_A.abc --out /tmp/preview
uv run --no-project --with numpy python -m scripts.music_spec.render_preview $D/yue2/en_s5.abc --transpose -1 --out /tmp/preview
```

Expect the pool summary to match the comparison doc. Then listen to both WAVs: the
melody should be audible over quiet chords, with no wrong-key clash between them
(a clash means the transposition was not applied to the chords).

## Phrase checker and sung preview

```bash
uv run --no-project --with numpy --with pronouncing python -m scripts.music_spec.phrase_check data/song_spec/drafts/kimi/en_C.abc
```

Expect `0/8 lines flagged` and one finding: the song's last note is not over the home chord.
To rebuild the calibration from the corpus (about 8 minutes):
`uv run --no-project --with music21 --with numpy python -m scripts.music_spec.phrase_corpus`; expect
`essen 8240 songs` and `bach 364 songs`, and an unchanged `git diff data/song_spec/phrase_calibration.json`.

```bash
uv run --no-project --with numpy --with pronouncing python -m scripts.music_spec.render_preview data/song_spec/drafts/claude/en_A.abc --out /tmp/pv
uv run --no-project --with numpy --with pronouncing python -m scripts.music_spec.render_preview data/song_spec/drafts/claude/en_A.abc --out /tmp/pv_old --plucked
```

Listen to both: the first should sound like one voice singing each line through, with breaths between lines;
the second like separate plucked notes. Neither should end in a long silence.

## MusicXML export

```bash
uv run --no-project --with music21 --with numpy --with pronouncing python -m scripts.music_spec.to_musicxml data/song_spec/drafts/claude/ru_A.abc --out /tmp/mx
```

Expect `... ok` (the file reads back with the same pitches, durations and syllables). Open
`/tmp/mx/claude_ru_A.musicxml` in MuseScore: the Russian syllables sit under the notes, hyphenated within
words, with chord symbols above the staff.
