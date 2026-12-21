---
status: live
topic: music-composer-fundamentals
---

# Composer fundamentals: manual verification guide

A hands-on check of what the composer-fundamentals build added: reading chords in their key, meters other than 4/4, modes, triplets and pickups, the blues/jazz/modal styles, MusicXML round trips, and the performance fixes from the final review. Everything here runs on the CPU in a few seconds. It needs no ComfyUI, no GPU and no ACE, and it makes no audio. The longest step (the final gate) takes about 40 seconds.

Each step gives the command, what to look at, what "right" looks like, and what failure looks like. Every command was run on branch `chibi-mesh-deform` (final-review fix wave, head `b26f5bfc` or later). The recorded output of each section is in `exp_output/composer_fundamentals_build/manual_guide/` (one `.txt` per section), so you can compare yours against it.

## Before you start

Open one terminal and keep using it for the whole guide: the variables below only live in that window. Paste this block once.

```bash
cd /home/newub/w/vamp-interface
PY=.venv-music/bin/python
W=exp_output/manual_check
mkdir -p $W/{dorian,meters,blues,triplet,edge,roundtrip,five}
git log --oneline -1
```

Right: the last line shows a commit at or after `b26f5bfc` ("fix(music): final review fix wave ..."). Everything you generate goes under `exp_output/manual_check/`, which you can delete when you are done: `rm -r exp_output/manual_check`.

Notes that apply to every step:

- Run commands from the repository root, with `$PY` (the music venv), without the `-I` flag. With `-I`, Python ignores the current folder and `python -m scripts.music_spec.compose` stops with `No module named 'scripts'`. That error means you are in the wrong folder or used `-I`.
- A "lead sheet" is the small text file `*.lead`: header lines, chords per bar, then one line of `syllable:pitch:length` per lyric line, where the length is in eighth notes. `compose` turns it into an `.abc` file plus a `.lyrics.json` sidecar. The sidecar carries what ABC cannot hold (the mode, exact triplet times, beat groups, the style).
- Russian lyrics in the repo examples are the existing `umka.v3.ru.txt` and the staged fixtures. Do not use the `umka_blues`, `umka_jazz` or `umka_modal` files: they are still under review.

## Happy path 1: analyse a progression and read its figures

The harmony reader takes a list of chord symbols, a key and a style, and says what each chord is in that key.

```bash
$PY - <<'PY'
from scripts.music_spec.harmony import analyse, parse_key
from scripts.music_spec.styles import get_style
key, style = parse_key("C"), get_style("common_practice")
prog = analyse(["C", "Am", "Dm", "G7", "C"], key, style)
for r in prog.readings:
    print(f"{r.symbol:5} figure={r.figure:6} function={r.function:3} kind={r.kind}")
print("cadence at the last chord:", prog.cadence_at(4, style))
print("unconfirmed:", prog.unconfirmed())
PY
```

Right:

```
C     figure=I      function=T   kind=diatonic
Am    figure=vi     function=T   kind=diatonic
Dm    figure=ii     function=S   kind=diatonic
G7    figure=V7     function=D   kind=diatonic
C     figure=I      function=T   kind=diatonic
cadence at the last chord: PAC
unconfirmed: []
```

Read it as: Roman-numeral figure (capital = major, small = minor), function (T tonic, S subdominant, D dominant), and `kind=diatonic` meaning the chord belongs to the key. `PAC` is a perfect authentic cadence (V7 then I). Failure looks like a Python traceback, a wrong figure (for example `G7` read as `II7`), or `cadence ... None` for this textbook ending.

## Edge case 1: an unconfirmed D7

A D7 in C leans toward G (it is V7 of V). If it does not go there, the reader names the problem instead of accepting it.

```bash
$PY - <<'PY'
from scripts.music_spec.harmony import analyse, parse_key, unconfirmed_message
from scripts.music_spec.styles import get_style
key, style = parse_key("C"), get_style("common_practice")
for chords in (["C", "D7", "G7", "C"], ["C", "D7", "F", "C"]):
    prog = analyse(chords, key, style)
    print(" ".join(chords))
    for r in prog.readings:
        print(f"  {r.symbol:4} {r.figure:7} kind={r.kind:10} confirmed={r.confirmed}")
    for i in prog.unconfirmed():
        print("  UNCONFIRMED:", unconfirmed_message(prog.readings[i], key))
PY
```

Right:

```
C D7 G7 C
  C    I       kind=diatonic   confirmed=None
  D7   V7/V    kind=applied    confirmed=True
  G7   V7      kind=diatonic   confirmed=None
  C    I       kind=diatonic   confirmed=None
C D7 F C
  C    I       kind=diatonic   confirmed=None
  D7   II7     kind=chromatic  confirmed=None
  F    IV      kind=diatonic   confirmed=None
  C    I       kind=diatonic   confirmed=None
  UNCONFIRMED: D7 is V7/V: it should go to G (or to another applied chord)
```

When D7 goes to G7 it is an applied chord (`V7/V`, confirmed). When it goes to F it is only a `chromatic` chord, and the message says where it should have gone. Failure: the second case printing no `UNCONFIRMED` line, or the first case being flagged.

## Edge case 2: a Dorian key in the lead sheet

This writes a lead sheet in F Dorian and carries it through ABC and the sidecar.

```bash
cat > $W/dorian/words.en.txt <<'EOF'
lang: en
[verse]
The l+ight is l+ow.
The n+ight is sl+ow.
[bridge]
The w+ind is c+old.
The st+ar is g+old.
EOF
cat > $W/dorian/dorian.lead <<EOF
meter: 4/4
key: F dorian
bpm: 80
lyrics: $W/dorian/words.en.txt
% verse
chords: Fm7 | Bb7 | Fm7 | Bb7
the:F4:2 light:Ab4:2 is:C5:4 low:Bb4:8
the:Ab4:2 night:G4:2 is:F4:4 slow:F4:8
% bridge
chords: Fm7 | Bb7 | Dm7 | Fm7
the:F4:2 wind:Ab4:2 is:C5:4 cold:D5:8
the:C5:2 star:Bb4:2 is:Ab4:4 gold:F4:8
EOF
$PY -m scripts.music_spec.compose $W/dorian/dorian.lead
grep '^K:' $W/dorian/dorian.abc
$PY -c "
import json;s=json.load(open('$W/dorian/dorian.lyrics.json'));print('sidecar keys:',s.get('keys'))"
$PY - <<PY
from scripts.music_spec.spec import load_draft
spec = load_draft("$W/dorian/dorian.abc")
print("declared keys:", [(t, str(k)) for t, k in spec.keys])
for r in spec.readings():
    print(f"{r.symbol:5} {r.figure:6} kind={r.kind}")
PY
```

Right:

```
exp_output/manual_check/dorian/dorian.abc
K:Cm
sidecar keys: [[0.0, 'F dorian']]
declared keys: [(0.0, 'F dorian')]
Fm7   i7     kind=modal
Bb7   IV7    kind=modal
Fm7   i7     kind=modal
Bb7   IV7    kind=modal
Fm7   i7     kind=modal
Bb7   IV7    kind=modal
Dm7   vi7    kind=modal
Fm7   i7     kind=modal
```

The ABC file says `K:Cm` on purpose: F Dorian and C minor share the same three flats, and ABC only carries the signature. The mode itself lives in the sidecar (`F dorian`) and is read back. The chords read as modal figures (`i7`, `IV7`, `vi7`), not as a flawed F minor. Failure: `sidecar keys: None` (the mode was lost), a `chromatic` kind for `Bb7`, or `declared keys` saying `F minor`.

## Happy path 2: build a 3/4 and a 6/8 draft and open the MIDI

```bash
cat > $W/meters/words.en.txt <<'EOF'
lang: en
[verse]
The l+ight is l+ow,
The n+ight is l+ong.
EOF
cat > $W/meters/waltz.lead <<EOF
meter: 3/4
key: C
bpm: 90
lyrics: $W/meters/words.en.txt
% verse
chords: C | G | G7 | C
the:E4:2 light:G4:2 is:F4:2 low:E4:4 ~:2
the:D4:2 night:F4:2 is:E4:2 long:C4:4 ~:2
EOF
cat > $W/meters/sixeight.lead <<EOF
meter: 6/8
key: C
bpm: 90
lyrics: $W/meters/words.en.txt
% verse
chords: C | G | G7 | C
the:E4:1 light:G4:2 is:F4:3 low:E4:4 ~:2
the:D4:1 night:F4:2 is:E4:3 long:C4:4 ~:2
EOF
for n in waltz sixeight; do
  $PY -m scripts.music_spec.compose $W/meters/$n.lead
  $PY -m scripts.music_symbolic.build $W/meters/$n.abc --out $W/meters/$n --to score | cut -c1-120
done
$PY - <<PY
import mido
for n in ("waltz", "sixeight"):
    mid = mido.MidiFile(f"$W/meters/{n}/midi/piano_score.mid")
    ts = [m for t in mid.tracks for m in t if m.type == "time_signature"]
    notes = [m for t in mid.tracks for m in t if m.type == "note_on" and m.velocity]
    print(n, "time signature:", f"{ts[0].numerator}/{ts[0].denominator}", "| notes:", len(notes))
PY
```

Right: each build prints one `[score] 0.2s {"form": {"draft_bars": 4, ...` line, and the last two lines read

```
waltz time signature: 3/4 | notes: 55
sixeight time signature: 6/8 | notes: 56
```

The note counts may differ by a few if the accompaniment is retuned; the time signatures must be exactly `3/4` and `6/8`. To listen, open `exp_output/manual_check/meters/waltz/midi/piano_score.mid` (and `sixeight/...`) in any MIDI player or MuseScore. By ear: the waltz leans on beat 1 of every three; the 6/8 has two main pulses per bar, each split in three. The score also appears as MusicXML in `.../score/*.musicxml`. The piece is 8 bars long: 2 added intro bars, your 4 bars, 2 added outro bars. Failure: the MIDI reports `4/4`, or the build stops with a traceback.

## Edge case 3: a 5/4 plan is rejected in common practice

The staged plan checker only accepts the meters a style allows.

```bash
cat > $W/edge/two.en.txt <<'EOF'
lang: en
[verse]
The l+ight is l+ow,
The n+ight is sl+ow.
EOF
$PY - <<PY
from scripts.music_spec import staged
two = staged.facts("$W/edge/two.en.txt")
plan = {"meter": "5/4", "meter_groups": "3+2", "key": "C", "bpm": 100, "climax_line": 1,
        "lines": [{"bars": 2, "group": "A"}, {"bars": 2, "group": "A'"}]}
print("5/4 under common_practice:")
for v in staged.validate_plan(two, {"plan": plan, "style": "common_practice"}):
    print("  REJECTED:", v)
print("4/4 under common_practice:", staged.validate_plan(two, {"plan": dict(plan, meter="4/4", meter_groups=None), "style": "common_practice"}) or "accepted")
print("5/4 under blues:")
for v in staged.validate_plan(two, {"plan": plan, "style": "blues"}):
    print("  REJECTED:", v)
PY
```

Right:

```
5/4 under common_practice:
  REJECTED: meter must be one of ['12/8', '2/4', '3/4', '4/4', '6/8']
4/4 under common_practice: accepted
5/4 under blues:
  REJECTED: meter must be one of ['4/4'] in the blues style
```

Failure: 5/4 accepted under either style. (The lead-sheet and MusicXML side still understands 5/4 with beat groups; see the round trips below.)

## Edge case 4: a pickup

A pickup is a lyric that starts before the barline. No shipped style allows it yet, so common practice must refuse it; the second line enables it in a throw-away style (nothing is saved).

```bash
cat > $W/edge/four.en.txt <<'EOF'
lang: en
[verse]
The l+ight is l+ow,
The n+ight is l+ong,
The r+oad is c+old,
The w+ind is str+ong.
EOF
$PY - <<PY
import dataclasses
from scripts.music_spec import staged, styles
lines = staged.facts("$W/edge/four.en.txt")
def arts(style):
    return {"plan": {"meter": "4/4", "key": "C", "bpm": 90, "climax_line": 1, "lines": [{"bars": 2, "group": g} for g in "ABCD"]},
            "harmony": {"lines": [{"chords": "C | G", "cadence": "HC"}, {"chords": "F | C", "cadence": "PC"},
                                  {"chords": "C | G", "cadence": "HC"}, {"chords": "G7 | C", "cadence": "PAC"}]},
            "skeleton": {"lines": [{"notes": "E4 | D4"}, {"notes": "F4 | E4"}, {"notes": "E4 | D4"}, {"notes": "D4 | C4"}]},
            "rhythm": {"lines": [{"rhythm": "~2 2 2 2 | 6 ~2"}, {"rhythm": "pickup: 2 | 4 2 10"},
                                 {"rhythm": "~2 2 2 2 | 6 ~2"}, {"rhythm": "~2 2 2 2 | 6 ~2"}]},
            "surface": {"lines": [{"pitches": "E4 F4 E4 D4"}, {"pitches": "G4 F4 A4 E4"},
                                  {"pitches": "E4 F4 E4 D4"}, {"pitches": "D4 F4 E4 C4"}]},
            "style": style}
print("common_practice:", staged.validate_rhythm(lines, arts("common_practice")))
styles.STYLES["pickup_demo"] = dataclasses.replace(styles.COMMON_PRACTICE, name="pickup_demo", form=styles.Form(pickups=True))
print("a style with pickups allowed:", staged.validate_rhythm(lines, arts("pickup_demo")) or "accepted")
PY
```

Right:

```
common_practice: ['line 2: pickups are not allowed in the common_practice style']
a style with pickups allowed: accepted
```

The rhythm text `pickup: 2 | 4 2 10` means: one lyric word (2 eighths, a quarter) before the barline, then the line proper. Failure: common practice accepting it, or the permitted style still rejecting it.

## Happy path 3: compose the blues fixture and read its brief

This is the 12-bar blues in F (the slow change) with the `blues` style. Two versions: each line sung through, and each line resting for its last two bars.

```bash
cat > $W/blues/words.en.txt <<'EOF'
lang: en
[verse]
the sun is low
the day is long
the road is home
EOF
cat > $W/blues/blues_through.lead <<EOF
meter: 4/4
key: F
bpm: 80
style: blues
lyrics: $W/blues/words.en.txt
% verse
chords: F7 | Bb7 | F7 | F7 | Bb7 | Bb7 | F7 | F7 | C7 | Bb7 | F7 | C7
the:C4:4 sun:Eb4:4 is:F4:8 low:C4:16
the:C4:4 day:Eb4:4 is:F4:8 long:D4:16
the:C4:4 road:Eb4:4 is:F4:8 home:C4:16
EOF
sed -e 's/the:C4:4 sun:Eb4:4 is:F4:8 low:C4:16/the:C4:2 sun:Eb4:2 is:F4:4 low:C4:8 ~:16/' \
    -e 's/the:C4:4 day:Eb4:4 is:F4:8 long:D4:16/the:C4:2 day:Eb4:2 is:F4:4 long:D4:8 ~:16/' \
    -e 's/the:C4:4 road:Eb4:4 is:F4:8 home:C4:16/the:C4:2 road:Eb4:2 is:F4:4 home:C4:8 ~:16/' \
    $W/blues/blues_through.lead > $W/blues/blues_rests.lead
$PY - <<'PY'
from scripts.music_spec import staged_run
from scripts.music_spec.styles import BLUES
print(staged_run.limits(BLUES))
PY
```

What you see is the brief the staged composer is given for the blues style. Right: it lists, among others,

- the cadences, with `I-held`, `PAC` (V7 then I7), `PC` (IV7 then I7) and `HC`;
- `plan: meter 4/4, 50-140 bpm` and `plan: the key's mode: major`;
- `blue notes ... major key b3, b5, b7`;
- `pushes: a stressed syllable 1 eighth(s) before a beat ... at most 30% ...`;
- `plan: form template twelve_bar_aab ... I7 | IV7/I7 | I7 | I7 | IV7 | IV7 | I7 | I7 | V7 | IV7 | I7 | I7/V7`;
- the chord menu `I7`, `IV7`, `V7`, with `its seventh need not fall`;
- `shuffle feel: eighths are written straight and played long-short; triplets (2/3, 4/3 eighths) fit the feel`.

Failure: an empty brief, a menu that does not name `I7`/`IV7`/`V7`, or a Python error. The full expected text is in `manual_guide/section4_blues_brief.txt`.

Now build both versions without transposition (so the chord names stay in F).

```bash
for n in blues_through blues_rests; do
  echo "== $n"
  $PY -m scripts.music_spec.compose $W/blues/$n.lead
  $PY -m scripts.music_symbolic.build $W/blues/$n.abc --out $W/blues/$n --to score --transpose 0 > $W/blues/$n.score.txt; echo "build rc=$?"
  $PY - <<PY
import json
f = json.load(open("$W/blues/$n/logs/score.json"))
print("style/texture/feel:", f["style"], f["texture"], f["feel"])
print("intro :", f["form"]["intro"])
print("outro :", f["form"]["outro"])
print("bars  :", f["form"]["bars"], "| last chords:", f["chords"][-2:])
PY
done
```

Right:

```
== blues_through
build rc=0
style/texture/feel: blues blues_shuffle shuffle
intro : 2 bars added: the last 2 bars of the draft quoted by the piano (melody +12 semitones)
outro : 2 bars added: Bb7 - F7 (the style's outro, F), final chord held
bars  : 16 | last chords: [[56.0, 'Bb7'], [60.0, 'F7']]
== blues_rests
build rc=0
style/texture/feel: blues blues_shuffle shuffle
intro : 2 bars added: bars 9-10 of the draft quoted by the piano (melody +12 semitones)
outro : the draft's own ending (2.00 bars after the voice)
bars  : 14 | last chords: [[48.0, 'F7'], [52.0, 'C7']]
```

## Final-fix check 1: a blues line that rests at its end builds an intro

This is the case of the `blues_rests` build just above: every line sings for two bars, then rests, so the draft ends in two bars of silence. Earlier the build crashed here (`max() of an empty list`).

Right: the build finishes (`build rc=0`) and the intro line says `bars 9-10 of the draft quoted by the piano`, meaning the intro quotes the last bars that actually have notes, not the empty bars at the very end. Failure: a traceback mentioning `max()` or `empty`, or an intro that quotes silence.

## Final-fix check 2: blues ends IV7 to I7

In the `blues_through` build above, the two added outro bars must be `Bb7 - F7`, that is IV7 then I7 in F, both sevenths, not plain triads and not IVmaj7. The `last chords` line shows `Bb7`, `F7`.

Right: `outro : 2 bars added: Bb7 - F7 (the style's outro, F), final chord held`. Failure: `Bb - F`, `Bbmaj7`, or a different closing pair. If you build with the default transposition (leave out `--transpose 0`) the key may move to F#, and the outro then reads `B7 - F#7`, which is the same IV7 to I7 a semitone up.

To have the machine check this and the matching jazz (IVmaj7 to Imaj7) and Dorian (the tonic minor seventh held) endings:

```bash
$PY -m pytest tests/music_symbolic/test_final_review_fixes.py -q -k "intro_quotes or outro_chords or jazz_build_passes_vocal_piano_sync"
```

Right: `6 passed, 11 deselected` (the time may differ). Failure: any `F` (failed) or `E` (error) in the dots line.

## Final-fix check 3: written triplets stay put under swing

A jazz line with three written triplet eighths on beat 3, and a straight pair of eighths in the second line. Under swing the triplet must keep its exact spacing, while the straight off-beat eighth is allowed to swing.

```bash
cat > $W/triplet/words.en.txt <<'EOF'
lang: en
[verse]
The l+ight is l+ow,
The n+ight is l+ong.
EOF
cat > $W/triplet/triplet.lead <<EOF
meter: 4/4
key: C
bpm: 120
style: jazz_standard
lyrics: $W/triplet/words.en.txt
% verse
chords: Dm7 G7 | Cmaj7 | Dm7 G7 | Cmaj7
~:4 the:E4:2/3 light:G4:2/3 is:F4:2/3 low:E4:8 ~:2
the:D4:1 night:F4:1 is:E4:2 long:C4:8 ~:4
EOF
$PY -m scripts.music_spec.compose $W/triplet/triplet.lead
$PY -c "
import json;print('sidecar timing (quarters):', json.load(open('$W/triplet/triplet.lyrics.json'))['timing'])"
$PY -m scripts.music_symbolic.build $W/triplet/triplet.abc --out $W/triplet/build --to score --transpose 0 | cut -c1-60
$PY - <<PY
import json
f = json.load(open("$W/triplet/build/logs/score.json"))
intro, lag = f["form"]["intro_quarters"], 0.04   # the 2 intro bars; 20 ms at 120 bpm is 0.04 quarter
print("feel:", f["feel"], "| style:", f["style"])
print("word    written  sounding")
written = [2, 7/3, 8/3, 3, 8, 8.5, 9, 10]
for w, wr in zip([v for v in f["vocal"] if v["kind"] == "word"], written):
    print(f"{w['syllable']:6} {wr:7.3f}  {w['onset_q'] - intro - lag:7.3f}")
PY
```

Right:

```
sidecar timing (quarters): [['2', '1/3'], ['7/3', '1/3'], ['8/3', '1/3'], ['3', '4'], ['8', '1/2'], ['17/2', '1/2'], ['9', '1'], ['10', '4']]
feel: swing | style: jazz_standard
word    written  sounding
the      2.000    2.000
light    2.333    2.333
is       2.667    2.667
low      3.000    3.000
the      8.000    8.000
night    8.500    8.593
is       9.000    9.000
long    10.000   10.000
```

The two columns match for the triplet words (`the light is`: 2.333 and 2.667 exactly), while the straight off-beat `night` moves from 8.500 to 8.593 (it swings). The `sounding` column has the intro (8 quarters) and the 20 ms vocal lag already removed so the two columns can be compared. Failure: `light` at about 2.40 or `is` at about 2.60 (the triplet was pulled onto the swing grid), or an `night` that does not move at all.

## Final-fix check 4: the 20 ms vocal lag passes QC

The jazz style sets the vocal 20 ms behind the band. The build records it, and the quality check (QC) must pair each vocal onset with its piano onset on the written grid and take that lag off before judging sync.

```bash
$PY - <<PY
import json
f = json.load(open("$W/triplet/build/logs/score.json"))
print("vocal_laid_back_ms:", f["accompaniment_rules"]["vocal_laid_back_ms"])
PY
$PY -m pytest tests/music_symbolic/test_final_review_fixes.py -q -k jazz_build_passes_vocal_piano_sync
```

Right:

```
vocal_laid_back_ms: 20.0
.                                                                        [100%]
1 passed, 16 deselected
```

(that test synthesises clicks exactly where the score puts each piano and vocal onset, runs `qc.sync`, and requires the median vocal-minus-piano difference to come out under 10 ms once the intended lag is taken off). Failure: `vocal_laid_back_ms` of 0.0 for a jazz build, or the test failing with a `vocal_piano_sync` / `median_signed_ms` message.

## Round trip 1: lead sheet to ABC plus sidecar to MusicXML and back

Use the existing Russian v3 draft (a 3/4 song in Eb with extended chords). The first step checks that rebuilding the ABC from the lead sheet reproduces the committed file.

```bash
cp data/song_spec/drafts/umka_v3/v3_ru_c1.lead $W/roundtrip/v3_ru_c1.lead
$PY -m scripts.music_spec.compose $W/roundtrip/v3_ru_c1.lead
diff <(sed 's/^%.*//' $W/roundtrip/v3_ru_c1.abc) <(sed 's/^%.*//' data/song_spec/drafts/umka_v3/v3_ru_c1.abc) && echo "ABC identical to the committed one"
$PY -m scripts.music_spec.to_musicxml $W/roundtrip/v3_ru_c1.abc --out $W/roundtrip/xml; echo "rc=$?"
$PY - <<PY
from scripts.music_spec.spec import load_draft
from scripts.music_spec.to_musicxml import check_roundtrip, roundtrip_readings
spec = load_draft("$W/roundtrip/v3_ru_c1.abc")
xml = "$W/roundtrip/xml/roundtrip_v3_ru_c1.musicxml"
print("problems:", check_roundtrip(spec, xml), "| chord readings that changed:", roundtrip_readings(spec, xml))
print("keys:", [(t, str(k)) for t, k in spec.keys], "| chords:", len(spec.chords))
PY
```

Right:

```
exp_output/manual_check/roundtrip/v3_ru_c1.abc
ABC identical to the committed one
exp_output/manual_check/roundtrip/xml/roundtrip_v3_ru_c1.musicxml ok
rc=0
problems: [] | chord readings that changed: []
keys: [(0.0, 'Eb')] | chords: 112
```

`ok` means: the file was re-imported, and the key signature, meter, and every chord reading (figure) match what the lead sheet declared. Now break the file on purpose, to see that the checker notices:

```bash
$PY - <<PY
import re
from scripts.music_spec.spec import load_draft
from scripts.music_spec.to_musicxml import check_roundtrip
src = "$W/roundtrip/xml/roundtrip_v3_ru_c1.musicxml"
bad = "$W/roundtrip/xml/doctored.musicxml"
open(bad, "w", encoding="utf-8").write(re.sub(r"<key>.*?</key>", "", open(src, encoding="utf-8").read(), flags=re.S))
print(check_roundtrip(load_draft("$W/roundtrip/v3_ru_c1.abc"), bad))
PY
```

Right: `['key at q0: declared Eb, read none']`. Failure: an empty list `[]` (the damage went unnoticed), or `ABC identical` missing (the lead-to-ABC step has changed).

A 5/4 song with beat groups takes the same road; the grouping travels in the sidecar and in the XML as `3+2`:

```bash
cp $W/meters/words.en.txt $W/five/words.en.txt
cat > $W/five/five.lead <<EOF
meter: 5/4
groups: 3+2
key: C
bpm: 90
lyrics: $W/five/words.en.txt
% verse
chords: C | G7 | C | G7
the:E4:2 light:G4:4 is:F4:4 low:E4:8 ~:2
the:D4:2 night:F4:4 is:E4:4 long:C4:8 ~:2
EOF
$PY -m scripts.music_spec.compose $W/five/five.lead
$PY -m scripts.music_spec.to_musicxml $W/five/five.abc --out $W/five/xml
grep -o '<beats>[0-9+]*</beats>' $W/five/xml/*.musicxml | sort -u
$PY -c "
import json;print('sidecar meter_groups:', json.load(open('$W/five/five.lyrics.json'))['meter_groups'])"
```

Right: `five_five.musicxml ok`, `<beats>3+2</beats>`, `sidecar meter_groups: [[0.0, '3+2']]`. Failure: `<beats>5</beats>` (the grouping was lost).

## Round trip 2: a transposed build keeps the mode

The performance builder moves a song into the singer's range. It must move the mode with it: F Dorian +2 semitones is G Dorian, never G minor.

```bash
$PY -m scripts.music_symbolic.build $W/dorian/dorian.abc --out $W/dorian/build --to score --transpose 2 | cut -c1-80
$PY - <<PY
import json
f = json.load(open("$W/dorian/build/logs/score.json"))
print("key:", f["form"]["key"], "| outro:", f["form"]["outro"])
print("musicxml_roundtrip_problems:", f["musicxml_roundtrip_problems"], "| roundtrip_readings:", f["roundtrip_readings"])
PY
grep -o '<mode>[a-z]*</mode>\|<fifths>-\?[0-9]*</fifths>' $W/dorian/build/score/dorian.musicxml
```

Right:

```
key: F dorian -> G dorian | outro: 2 bars added: the tonic Gm held (G dorian)
musicxml_roundtrip_problems: [] | roundtrip_readings: []
<fifths>-1</fifths>
<mode>dorian</mode>
```

G Dorian has one flat (`-1`), and the XML says `dorian`. Failure: `G minor` or `G aeolian` in the key line, `<mode>minor</mode>`, or a non-empty problems list.

## Whole-gate check

The automated suites for the music code and the saved verdict snapshots:

```bash
$PY -m scripts.music_spec.style_regression --diff; echo "rc=$?"
$PY -m pytest tests/music_spec tests/music_symbolic -q 2>&1 | tail -2
```

Right: `no differences` with `rc=0` (no recorded validator, feasibility or draft verdict changed), then a final line like `1468 passed, 117 skipped, 3 deselected in 40.50s`. The count may be higher if tests were added after this guide; there must be no `failed` or `error`. The 117 skips and 3 deselected tests are the audio and GPU ones that need other machines. Failure: any `failed`, or `style_regression` printing differences (each is a line naming the entry that changed).

## Cleaning up

```bash
rm -r exp_output/manual_check
```

Nothing in this guide writes audio, touches ComfyUI or changes tracked files, so `git status` should look the same before and after.
