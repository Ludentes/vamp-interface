"""Build blues_ru_v3 (or its contrast without blue notes) from its stage tables: run the staged validators, write the
.lead, compile it, then write the band's answers into the compiled ABC's instrumental voice.
Usage (repo root): .venv-music/bin/python -m exp_output.fundamentals_acceptance.blues_rewrite.build_song_v3 [plain] [v4]
The .lead format has no instrumental notes, so recompiling the .lead with compose.py alone LOSES the answers."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from scripts.music_spec import compose, staged as S  # noqa: E402

VER = "v4" if "v4" in sys.argv[1:] else "v3"          # v4: new words on the same music
REL = f"exp_output/fundamentals_acceptance/blues_rewrite/umka_blues_{VER}.ru.txt"
PLAIN = "plain" in sys.argv[1:]
NAME = f"blues_ru_{VER}_plain" if PLAIN else f"blues_ru_{VER}"
BPM = 92
CHOP = "~1 1 1 1 2 1 ~1 | 1 1 2 "           # call: da-da-da-DAA-da, stop, DA-da-DAA
PUSH = "~1 1 1 1 2 1 2 1 2 "                # the same call run together: the sixth syllable leans over the barline
EARLY = "~1 1 1 1 | 2 1 3 ~2 | ~8"          # tail: a breath; the landing comes an eighth before beat 3
KNOCK = "1 2 ~2 1 1 1 2 ~2 | ~8"            # tail: two syllables run on from the call, the band has the downbeat, four more
PAUSE = "~2 2 | 1 1 1 1 2 ~2 | ~8"          # the last line: a wait, then every stress of the last sentence on a beat
# Each stanza gets its own melody letters: the harmony validator allows "same melody, new chords" only inside one
# stanza. A primed line shares chords' shape and skeleton, not pitches.
I_, IV_ = "E7 | A7 | E7 | E7", "A7 | A7 | E7 | E7"
B7, B_ = "B7 | A7 | E7 | E7 B7", "A4 B4 A4 B4 A4 A4 G4 E4 E4 F#4 G4 G#4 A4 B4"     # answer: G turns into G#, climbs
SKB = "B4 | A4 | G#4 | G#4 B4"
A_ = "E4 G4 E4 G4 E4 G4 E4 A4 G4 E4 E4 G4 E4 E4"      # the riff: rocks between home and the blue third
LINES = [("A", I_, "PC", "E4 | G4 | E4 | E4", CHOP + EARLY, A_), ("A", IV_, "PC", "E4 | G4 | E4 | E4", CHOP + EARLY, A_),
         ("B", B7, "HC", SKB, PUSH + EARLY, B_),
         # up the stairs, a floor at a time ...
         ("C", I_, "PC", "E4 | G4 | B4 | B4", CHOP + KNOCK, "E4 G4 E4 G4 E4 G4 E4 A4 G4 B4 B4 A4 A4 B4"),
         # ... and the same start, then all the way down
         ("C'", IV_, "PC", "E4 | G4 | B4 | E4", CHOP + KNOCK, "E4 G4 E4 G4 E4 G4 E4 A4 E4 G4 B4 G4 E4 E4"),
         ("D", B7, "HC", SKB, CHOP + EARLY, B_),
         # a question that ends in the air ...
         ("E", I_, "PC", "E4 | G4 | E4 | B4", PUSH + KNOCK, "E4 G4 E4 B4 A4 A4 E4 G4 E4 G4 E4 G4 A4 B4"),
         # ... asked again, louder, then a mutter
         ("E'", IV_, "PC", "E4 | G4 | E4 | E4", PUSH + KNOCK, "E4 B4 A4 B4 A4 A4 E4 G4 E4 G4 G4 E4 E4 E4"),
         # the top note, then the sweet third at the very end
         ("F", "B7 | A7 | E7 | E7", "PC", "B4 | A4 | G#4 | G#4", CHOP + PAUSE,
          "A4 B4 A4 D5 B4 A4 G4 A4 E4 G#4 F#4 E4 F#4 G#4")]


def plain(p: str, eighth: int) -> str:
    """A blue note's neighbour in the plain major scale: G is F# in bars 1-2 (over A7 the G# would clash), G# after."""
    return {"D5": "C#5", "G4": "F#4" if eighth < 16 else "G#4"}.get(p, p)


def onsets(rhythm: str) -> list[int]:
    out, t = [], 0
    for x in rhythm.replace("|", " ").split():
        if x[0] != "~":
            out.append(t)
        t += int(x.lstrip("~"))
    assert t == 32, (t, rhythm)
    return out


for *_, r_, p_ in LINES:
    assert len(onsets(r_)) == len(p_.split()) == 14
if PLAIN:   # the one decision changed: no blue notes
    LINES = [(g, c, cad, " | ".join(" ".join(plain(n, 8 * i) for n in b.split()) for i, b in enumerate(sk.split(" | "))), r_,
              " ".join(plain(n, t) for n, t in zip(p_.split(), onsets(r_)))) for g, c, cad, sk, r_, p_ in LINES]
# the band's answers: (eighth in the line, pitch, eighths), an octave above the voice
LICK = {"A1": "23 B5 1, 24 D6 1, 25 E6 2, 27 D6 1, 28 B5 1, 29 G5 1, 30 E5 2",
        "A2": "23 G5 1, 24 G#5 1, 25 B5 2, 27 E6 1, 28 D6 2, 30 B5 2",
        "B": "23 D6 1, 24 C#6 2, 26 C6 2, 28 B5 3",
        "L": "24 D6 1, 25 B5 1, 26 G5 1, 27 G#5 1, 28 E5 4"}
if PLAIN:
    LICK = {"A1": "23 B5 1, 24 C#6 1, 25 E6 2, 27 C#6 1, 28 B5 1, 29 G#5 1, 30 E5 2",
            "A2": "23 F#5 1, 24 G#5 1, 25 B5 2, 27 E6 1, 28 C#6 2, 30 B5 2",
            "B": "23 E6 1, 24 C#6 2, 26 G#5 2, 28 B5 3",
            "L": "24 C#6 1, 25 B5 1, 26 F#5 1, 27 G#5 1, 28 E5 4"}

lines = S.facts(REL)
a = {"style": "blues",
     "plan": {"meter": "4/4", "key": "E", "bpm": BPM, "climax_line": 9, "template": "twelve_bar_aab",
              "lines": [{"bars": 4, "group": x[0]} for x in LINES]},
     "harmony": {"lines": [{"chords": x[1], "cadence": x[2]} for x in LINES]},
     "skeleton": {"lines": [{"notes": x[3]} for x in LINES]},
     "rhythm": {"lines": [{"rhythm": x[4]} for x in LINES]},
     "surface": {"lines": [{"pitches": x[5]} for x in LINES]}}
(HERE / f"{NAME}.stages.json").write_text(json.dumps(a, ensure_ascii=False, indent=1), encoding="utf-8")
for stage in ("plan", "harmony", "skeleton", "rhythm", "surface"):
    v = getattr(S, "validate_" + stage)(lines, a)
    print(f"validate_{stage}: {len(v)} violations")
    for x in v:
        print("  -", x)
text = S.assemble(lines, a, REL, NAME).splitlines()
text[0] = (f"# {NAME}: rhythm first (rhythm.md), built by build_song_v3.py. The band's answers are only in the .abc "
           "(voice Ins): this format cannot hold them")
lead = HERE / f"{NAME}.lead"
lead.write_text("\n".join(text) + "\n", encoding="utf-8")
compose.main([str(lead)])


def ins_bars(lick: str) -> list[str]:
    """Four ABC bars (L:1/32) of one line's answer."""
    ev, t = [], 0
    for item in lick.split(", "):
        at, p, d = item.split()
        if int(at) > t:
            ev.append((t, None, int(at) - t))
        ev.append((int(at), p, int(d)))
        t = int(at) + int(d)
    if t < 32:
        ev.append((t, None, 32 - t))
    out = [""] * 4
    for at, p, d in ev:
        while d:
            n = min(d, 8 - at % 8)
            for j, u in enumerate(us := compose.split_units(n * 4)):
                tie = "-" if p and (j < len(us) - 1 or n < d) else ""
                out[at // 8] += f"{compose.abc_pitch(p) if p else 'z'}{u}{tie}"
            at, d = at + n, d - n
    return out


abc = lead.with_suffix(".abc")
src, k = abc.read_text(encoding="utf-8").splitlines(), 0
for i, ln in enumerate(src):
    if ln == "Z4|":
        src[i] = "|".join(ins_bars(LICK["L" if k == 8 else ("A1", "A2", "B")[k % 3]])) + "|"
        k += 1
assert k == 9, k
abc.write_text("\n".join(src) + "\n", encoding="utf-8")
