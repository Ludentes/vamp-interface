"""Build blues_ru_v2 (or its contrast without blue notes) from its stage tables: run the staged validators, write the
.lead, compile it, then write the band's answers into the compiled ABC's instrumental voice.
Usage (repo root): .venv-music/bin/python -m exp_output.fundamentals_acceptance.blues_rewrite.build_song [plain]
The .lead format has no instrumental notes, so recompiling the .lead with compose.py alone LOSES the answers."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from scripts.music_spec import compose, staged as S  # noqa: E402

REL = "exp_output/fundamentals_acceptance/blues_rewrite/umka_blues_v2.ru.txt"
PLAIN = sys.argv[1:] == ["plain"]
NAME = "blues_ru_v2_plain" if PLAIN else "blues_ru_v2"
BPM = 92
CHOP = "~1 1 1 1 2 1 ~1 | 1 1 2 ~1 "        # call: da-da-da-DAA-da, stop, DA-da-DAA, breath
PUSH = "~1 1 1 1 2 1 2 1 2 ~1 "             # the same call run together: the seventh syllable leans over the barline
EARLY = "1 1 1 | 2 1 3 ~2 | ~8"             # tail: the landing comes an eighth before beat 3
KNOCK = "1 2 ~1 1 1 1 2 ~2 | ~8"            # tail: the voice stops, the band has the downbeat, then four syllables
PAUSE = "~3 1 | 2 1 1 1 3 ~8"               # the last line only: a comic wait before the last sentence
LAST_CALL = "~1 1 1 1 2 1 ~1 | 1 1 2 "
I_, IV_ = "E7 | A7 | E7 | E7", "A7 | A7 | E7 | E7"
SKA, SKB = "E4 | G4 | E4 | E4", "B4 | A4 | G#4 | G#4 B4"
# per line: (melody letter, chords, cadence, skeleton, rhythm, pitches). Each stanza gets its own letters: the harmony
# validator allows "same melody, new chords" only inside one stanza (report.md, *Refusals*).
CA, CB = "E4 E4 E4 G4 E4 G4 E4 A4", "B4 B4 A4 B4 A4 A4 G4 E4"     # calls of the A lines and of the answers
TA, TK = "G4 E4 E4 G4 F#4 E4", "E4 G4 E4 E4 E4 E4"                # complaint tails: blue third, fall home; the second walks on one note
TB, TL = "E4 F#4 G4 G#4 A4 B4", "E4 G#4 F#4 E4 F#4 E4"             # answers: G turns into G# and climbs; the last falls home
CL = "B4 B4 A4 D5 B4 A4 G4 E4"                                      # the last answer's call holds the top note
if PLAIN:   # the one decision changed: every blue note (G, D) becomes its neighbour in the plain major scale
    CA, CB = "E4 E4 E4 F#4 E4 F#4 E4 A4", "B4 B4 A4 B4 A4 A4 F#4 E4"
    TA, TK = "F#4 E4 E4 G#4 F#4 E4", "E4 F#4 E4 E4 E4 E4"
    TB, CL = "E4 F#4 F#4 G#4 A4 B4", "B4 B4 A4 C#5 B4 A4 F#4 E4"
    SKA = "E4 | E4 | E4 | E4"
B7 = "B7 | A7 | E7 | E7 B7"
LINES = [("A", I_, "PC", SKA, CHOP + EARLY, f"{CA} {TA}"), ("A", IV_, "PC", SKA, CHOP + EARLY, f"{CA} {TA}"),
         ("B", B7, "HC", SKB, PUSH + EARLY, f"{CB} {TB}"),
         ("C", I_, "PC", SKA, CHOP + KNOCK, f"{CA} {TK}"), ("C", IV_, "PC", SKA, CHOP + KNOCK, f"{CA} {TK}"),
         ("D", B7, "HC", SKB, CHOP + EARLY, f"{CB} {TB}"),
         ("E", I_, "PC", SKA, PUSH + KNOCK, f"{CA} {TK}"), ("E", IV_, "PC", SKA, PUSH + KNOCK, f"{CA} {TK}"),
         ("F", "B7 | A7 | E7 | E7", "PC", "B4 | A4 | G#4 | E4", LAST_CALL + PAUSE, f"{CL} {TL}")]
# the band's answers: (eighth in the line, pitch, eighths), an octave above the voice
LICK = {"A1": "23 B5 1, 24 D6 1, 25 E6 2, 27 D6 1, 28 B5 1, 29 G5 1, 30 E5 2",
        "A2": "23 G5 1, 24 G#5 1, 25 B5 2, 27 E6 1, 28 D6 2, 30 B5 2",
        "B": "23 D6 1, 24 C#6 2, 26 C6 2, 28 B5 3",
        "L": "25 D6 1, 26 B5 1, 27 G5 1, 28 G#5 1, 29 E5 3"}
if PLAIN:
    LICK = {"A1": "23 B5 1, 24 C#6 1, 25 E6 2, 27 C#6 1, 28 B5 1, 29 G#5 1, 30 E5 2",
            "A2": "23 F#5 1, 24 G#5 1, 25 B5 2, 27 E6 1, 28 C#6 2, 30 B5 2",
            "B": "23 E6 1, 24 C#6 2, 26 G#5 2, 28 B5 3",
            "L": "25 C#6 1, 26 B5 1, 27 F#5 1, 28 G#5 1, 29 E5 3"}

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
text[0] = (f"# {NAME}: rhythm first (rhythm.md), built by build_song.py. The band's answers are only in the .abc "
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
