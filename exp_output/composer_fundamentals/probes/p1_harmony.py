"""Probe 1: chromatic harmony through the plan/harmony vocabulary, the stage validators, the scorers and the
renderer's voicing. Run from the repo root:
    CUDA_VISIBLE_DEVICES= nice -n 15 .venv-music/bin/python -I exp_output/composer_fundamentals/probes/p1_harmony.py
Writes p1_harmony.json next to this file. Read-only against production code.
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from scripts.music_spec import score_spec, staged, styles  # noqa: E402
from scripts.music_spec.spec import Note, Spec, native_symbol, parse_chord  # noqa: E402
from scripts.music_symbolic import accomp  # noqa: E402

OUT = {}
CP, ES = styles.COMMON_PRACTICE, styles.ELECTRO_SWING
C = 0

# ---- 1. vocabulary: can each device be written, what does it parse to, what reaches the ABC, what role -------
DEVICES = {
    "V/V (D7)": "D7", "V/V inverted (D7/F#)": "D7/F#", "V/vi (E7)": "E7", "V/ii (A7)": "A7", "V/IV (C7)": "C7",
    "vii°7/V (F#dim7)": "F#dim7", "viiø7/V (F#m7b5)": "F#m7b5",
    "iv borrowed (Fm)": "Fm", "iv6 (Fm6)": "Fm6", "bVI (Ab)": "Ab", "bVII (Bb)": "Bb", "bIII (Eb)": "Eb",
    "ii°/iiø7 borrowed (Dm7b5)": "Dm7b5",
    "Neapolitan bII6 (Db/F)": "Db/F", "It+6 (Ab C F#) as Ab7 no 5": "Ab7(no5)",
    "Fr+6 (Ab C D F#) as Ab7b5/D?": "Ab7b5", "Ger+6 (Ab C Eb F#) as Ab7": "Ab7",
    "ct°7 of I (D#dim7/C ... spelled Ebdim7)": "Ebdim7", "passing #i°7 (C#dim7)": "C#dim7",
    "tritone sub of V (Db7)": "Db7", "chromatic mediant III (E)": "E", "chromatic mediant bIII (Eb)": "Eb",
    "chromatic mediant VI (A)": "A", "doubly chromatic bvi (Abm)": "Abm",
    "G7b9": "G7b9", "G7#9": "G7#9", "G7#11": "G7#11", "G7b13": "G7b13", "G7alt": "G7alt", "G13b9": "G13b9",
    "line cliché Cm(maj7)": "Cm(maj7)", "line cliché C/B": "C/B", "line cliché C/Bb": "C/Bb", "C+ (aug)": "Caug",
    "Picardy (C in Cm)": "C", "blues I7 (C7)": "C7", "blues IV7 (F7)": "F7",
}
vocab = {}
for name, sym in DEVICES.items():
    try:
        c = parse_chord(0.0, sym)
        vocab[name] = {"symbol": sym, "pcs": sorted(c.pcs), "quality": c.quality, "class": styles.chord_quality(c),
                       "abc_native": native_symbol(sym), "role_cp_in_C": CP.role(c, C), "role_es_in_C": ES.role(c, C),
                       "dominant": c.dominant}
    except Exception as e:
        vocab[name] = {"symbol": sym, "error": repr(e)[:160]}
OUT["vocabulary"] = vocab


# ---- 2. validate_harmony: cadence lines that use the devices --------------------------------------------------
def lines_fixture(n):
    from scripts.music_spec.staged import Line
    return [Line(i, "verse", ["la"] * 6, [True, False] * 3, list(range(6)), [False] * 6, "." if i == n - 1 else ",")
            for i in range(n)]


def harmony(chord_lines, key="C", style="common_practice"):
    L = lines_fixture(len(chord_lines))
    a = {"plan": {"meter": "4/4", "key": key, "bpm": 100, "climax_line": 1,
                  "lines": [{"bars": len(ch.split("|")), "group": chr(65 + i)} for i, (ch, _) in enumerate(chord_lines)]},
         "harmony": {"lines": [{"chords": ch, "cadence": cad} for ch, cad in chord_lines]}, "style": style}
    return staged.validate_harmony(L, a)


OPEN = ("C | G", "HC")
CASES = {
    "secondary dominant chain C A7 | Dm G7 | C (PAC)": [OPEN, ("C A7 | Dm G7 | C", "PAC")],
    "V/V before HC: C | D7 G (HC)": [("C | D7 G", "HC"), ("C | G7 C", "PAC")],
    "applied vii°7/V: C | F#dim7 G (HC)": [("C | F#dim7 G", "HC"), ("C | G7 C", "PAC")],
    "borrowed iv: C Fm | C (PC, minor plagal)": [OPEN, ("C Fm | C", "PC")],
    "bVI-bVII-I (Mario cadence) as PAC": [OPEN, ("C | Ab Bb | C", "PAC")],
    "deceptive to bVI: G7 Ab (DC)": [("C | G7 Ab", "DC"), ("C | G7 C", "PAC")],
    "Neapolitan Db/F G7 C (PAC)": [OPEN, ("C | Db/F G7 | C", "PAC")],
    "Ger+6 Ab7 to V (HC)": [("C | Ab7 G", "HC"), ("C | G7 C", "PAC")],
    "tritone sub Db7 C (PAC) common practice": [OPEN, ("C | Dm7 Db7 | C", "PAC")],
    "tritone sub Db7 C (PAC) electro_swing": [("C | G7", "HC"), ("C | Dm7 Db7 | C", "PAC")],
    "backdoor Bb7 C (PAC) common practice": [OPEN, ("C | Fm7 Bb7 | C", "PAC")],
    "Picardy in Cm: Cm | G7 C (PAC)": [("Cm | G7", "HC"), ("Cm | G7 C", "PAC")],
    "chromatic mediant C | E Am (DC-like)": [OPEN, ("C | E Am | G7 C", "PAC")],
    "ct°7 C Ebdim7 | C (embellishing)": [OPEN, ("C Ebdim7 | G7 C", "PAC")],
    "blues I7 start: C7 | F7 | C7 | G7 (HC) then PAC": [("C7 | F7 | C7 | G7", "HC"), ("F7 | C7 | G7 | C7", "PAC")],
    "blues I7 final in electro_swing": [("C7 | F7 | C7 | G7", "HC"), ("F7 | C7 | G7 | C7", "PAC")],
    "modulation to G: C | D7 G | Am D7 | G (PAC in G)": [OPEN, ("C | D7 G | Am D7 | G", "PAC")],
    "three chords in a bar (ii V I)": [OPEN, ("Dm7 G7 C | C", "PAC")],
}
hv = {}
for name, lines in CASES.items():
    key = "Cm" if "Cm" in name else "C"
    style = "electro_swing" if "electro_swing" in name else "common_practice"
    try:
        hv[name] = harmony(lines, key, style)
    except Exception as e:
        hv[name] = ["EXC " + repr(e)[:200]]
OUT["validate_harmony"] = hv


# ---- 3. surface rules on chromatic tones (validate_surface) --------------------------------------------------
def surface(chords1, skel1, pitches1, rhythm1="~2 2 2 2 | 6 ~2", key="C", style="common_practice"):
    from scripts.music_spec.staged import Line
    L = [Line(0, "verse", ["the", "light", "is", "low"], [False, True, False, True], [0, 1, 2, 3],
              [True, False, True, False], ","),
         Line(1, "verse", ["the", "night", "is", "long"], [False, True, False, True], [0, 1, 2, 3],
              [True, False, True, False], ".")]
    a = {"plan": {"meter": "4/4", "key": key, "bpm": 80, "climax_line": 1,
                  "lines": [{"bars": 2, "group": "A"}, {"bars": 2, "group": "B"}]},
         "harmony": {"lines": [{"chords": chords1, "cadence": "HC"}, {"chords": "G7 | C", "cadence": "PAC"}]},
         "skeleton": {"lines": [{"notes": skel1}, {"notes": "D4 | C4"}]},
         "rhythm": {"lines": [{"rhythm": rhythm1}, {"rhythm": "~2 2 2 2 | 6 ~2"}]},
         "surface": {"lines": [{"pitches": pitches1}, {"pitches": "D4 B3 D4 C4"}]}, "style": style}
    return staged.validate_surface(L, a)


SURF = {
    # Ger+6 Ab7 -> G: the melody's F# (Gb, the chord's 'seventh' as spelled) rises to G, as an aug6 must
    "Ger+6 F#->G rises (correct voice leading)": ("Ab7 | G", "C4 | G4", "C4 F#4 G4 G4"),
    "Ger+6 written as Ab7, melody F#->G->?": ("C Ab7 | G", "E4 F#4 | G4", "E4 F#4 G4 G4"),
    # V/V D7 -> G: F# is the secondary leading tone. Leaping away from it should be flagged; is it?
    "secondary leading tone F# over D7 leaps away (C4) into G": ("C D7 | G", "E4 F#4 | D4", "E4 F#4 C4 D4"),
    "secondary leading tone resolves F#->G": ("C D7 | G", "E4 F#4 | G4", "E4 F#4 G4 G4"),
    # N6: Db/F -> G7: b2 (Db) goes down to the leading tone B (a diminished third)
    "N6 Db -> B (dim third, correct)": ("Db/F | G", "Db4 | B3", "Db4 F4 Db4 B3"),
    # borrowed iv: Ab (b6) should fall to G
    "borrowed iv Fm: Ab -> G": ("C Fm | G", "E4 Ab4 | G4", "E4 Ab4 G4 G4"),
    # chromatic passing tone between chord tones (C C# D over C -> Dm)
    "chromatic passing tone C# between C and D": ("C Dm | G", "C4 D4 | G4", "C4 C#4 D4 G4"),
    # blue note b3 over a tonic in common practice
    "blue third Eb over C, common practice": ("C | G", "G4 | D4", "G4 Eb4 G4 D4"),
}
sv = {}
for name, args in SURF.items():
    try:
        sv[name] = surface(*args)
    except Exception as e:
        sv[name] = ["EXC " + repr(e)[:200]]
OUT["validate_surface"] = sv


# ---- 4. scorers: in-key share (G3), chord_tone_fit, cadence, key_drift ---------------------------------------
def mk_spec(key, chords, melody, style="common_practice", bpm=100):
    """melody: list of (onset, pitch, dur) in quarters; chords: list of (time, symbol); 4/4 bars."""
    end = max(o + d for o, _, d in melody)
    nb = int(-(-end // 4))
    bars = [(4.0 * i, 4.0, (4, 4)) for i in range(nb)]
    notes = [Note(o, p, d, "la", 0) for o, p, d in melody]
    s = Spec("probe", bpm, key, bars, notes, [parse_chord(t, s) for t, s in chords], [], None, "", style)
    s.key_changes = 0
    return s


def run_scores(s):
    g = score_spec.gates(s)
    h = score_spec.harmony_scores(s)
    k = score_spec.held_out_scores(s)
    total = sum(n.dur for n in s.notes)
    inkey = sum(n.dur for n in s.notes if n.pitch % 12 in s.scale) / total
    return {"G3_key": g["G3_key"], "in_key_share": round(inkey, 3), **{k_: round(v, 3) for k_, v in h.items()},
            "key_drift": round(k["key_drift"], 3)}


SC = {}
# A diatonic reference: C | Am | Dm G7 | C, melody on chord tones
SC["diatonic reference"] = run_scores(mk_spec("C", [(0, "C"), (4, "Am"), (8, "Dm"), (10, "G7"), (12, "C")],
    [(0, 64, 2), (2, 67, 2), (4, 69, 2), (6, 72, 2), (8, 65, 2), (10, 71, 2), (12, 72, 4)]))
# Secondary dominants with their chromatic chord tones sung (F#, G#, C#): about 40 % of the duration chromatic
SC["secondary dominants, melody sings the applied leading tones"] = run_scores(mk_spec("C",
    [(0, "C"), (4, "E7"), (8, "A7"), (12, "D7"), (16, "G7"), (20, "C")],
    [(0, 64, 4), (4, 68, 4), (8, 73, 4), (12, 66, 4), (16, 65, 4), (20, 64, 4)]))
# Borrowed chords (iv, bVI, bVII) sung on their own tones (Ab, Bb, Eb)
SC["modal mixture C | Fm | Ab | Bb | C, melody on the borrowed tones"] = run_scores(mk_spec("C",
    [(0, "C"), (4, "Fm"), (8, "Ab"), (12, "Bb"), (16, "C")],
    [(0, 67, 4), (4, 68, 4), (8, 63, 4), (12, 70, 4), (16, 72, 4)]))
# Picardy third in C minor: ends on C major
SC["Picardy: Cm | Fm | G7 | C in Cm"] = run_scores(mk_spec("Cm", [(0, "Cm"), (4, "Fm"), (8, "G7"), (12, "C")],
    [(0, 67, 4), (4, 68, 4), (8, 67, 2), (10, 71, 2), (12, 72, 4)]))
SC["no Picardy: Cm | Fm | G7 | Cm in Cm"] = run_scores(mk_spec("Cm", [(0, "Cm"), (4, "Fm"), (8, "G7"), (12, "Cm")],
    [(0, 67, 4), (4, 68, 4), (8, 67, 2), (10, 71, 2), (12, 72, 4)]))
# Backdoor bVII7 -> I and tritone sub bII7 -> I approaching the final tonic, common practice
SC["backdoor Fm7 Bb7 | C, common practice"] = run_scores(mk_spec("C", [(0, "C"), (4, "Fm7"), (6, "Bb7"), (8, "C")],
    [(0, 64, 4), (4, 68, 2), (6, 70, 2), (8, 72, 4)]))
SC["tritone sub Dm7 Db7 | C, common practice"] = run_scores(mk_spec("C", [(0, "C"), (4, "Dm7"), (6, "Db7"), (8, "C")],
    [(0, 64, 4), (4, 65, 2), (6, 65, 2), (8, 64, 4)]))
# Blues in C, 12 bars of dominant sevenths with b3/b7 in the melody, common practice vs electro_swing blue notes
blues_chords = [(0, "C7"), (4, "F7"), (8, "C7"), (16, "F7"), (24, "C7"), (32, "G7"), (36, "F7"), (40, "C7"), (44, "G7")]
blues_mel = [(0, 67, 2), (2, 70, 2), (4, 69, 2), (6, 63, 2), (8, 64, 4), (16, 65, 2), (18, 68, 2), (20, 67, 4),
             (24, 70, 2), (26, 67, 2), (28, 64, 4), (32, 71, 2), (34, 74, 2), (36, 72, 2), (38, 70, 2), (40, 67, 4),
             (44, 67, 4)]
SC["12-bar blues in C, common practice"] = run_scores(mk_spec("C", blues_chords, blues_mel))
SC["12-bar blues ending on I7 (no turnaround), common practice"] = run_scores(mk_spec("C", blues_chords[:-1], blues_mel[:-1]))
SC["12-bar blues in C, electro_swing profile (blue notes)"] = run_scores(mk_spec("C", blues_chords, blues_mel,
                                                                                   "electro_swing", 120))
# A modulation C -> G written in one key: 8 bars in G after 4 in C
SC["modulation C -> G (written in C)"] = run_scores(mk_spec("C",
    [(0, "C"), (4, "D7"), (8, "G"), (12, "Am"), (16, "D7"), (20, "G"), (24, "C"), (28, "D7"), (32, "G")],
    [(0, 64, 4), (4, 66, 4), (8, 67, 4), (12, 69, 4), (16, 66, 4), (20, 67, 4), (24, 64, 4), (28, 66, 4), (32, 67, 4)]))
OUT["scores"] = SC

# key change in the lead sheet / ABC: does the format carry K: changes, and what does G0 say?
from scripts.music_spec.spec import from_abc  # noqa: E402
abc = ('X:1\nT:\nM:4/4\nL:1/32\nQ:1/4=100\nV: Vocal clef=treble name="Vocal Melody" snm="Vocal"\n'
       'V: Ins clef=treble name="Ins Melody" snm="Inst."\nK:C\n% verse\nV: Vocal\n'
       '"C"=c32|"G7"=B32|[K:G]"G"=G32|"D7"^F32|\nV: Ins\nz32|z32|[K:G]z32|z32|\n')
try:
    s = from_abc(abc)
    OUT["abc_key_change"] = {"key_changes": s.key_changes, "key": s.key}
except Exception as e:
    OUT["abc_key_change"] = {"error": repr(e)[:300]}

# ---- 5. renderer voicings for chromatic chords (accomp.voicing, the nocturne and the stabs) ------------------
REND = {}
prev = None
for name in ("D7", "F#dim7", "Fm6", "Ab", "Bb", "Db/F", "Ab7", "Ab7b5", "Ebdim7", "Db7", "E", "G7b9", "G7#9", "G7#11",
             "G7b13", "G7alt", "G13b9", "Cm(maj7)", "C/B", "C/Bb", "Caug", "C7", "F7"):
    c = parse_chord(0.0, name)
    b = accomp.bass_pitch(c, None)
    v = accomp.voicing(c, b, 70, None, 4)
    REND[name] = {"bass": b, "bass_pc_ok": b % 12 == c.bass, "voicing": v, "voicing_pcs": sorted({p % 12 for p in v}),
                  "all_in_chord": all(p % 12 in c.pcs for p in v),
                  "guide_tones_kept": [x for x in accomp.tone_priority(c)[:2] if (c.root + x) % 12 in {p % 12 for p in v}],
                  "priority": accomp.tone_priority(c)}
OUT["render_voicing"] = REND

Path(__file__).with_suffix(".json").write_text(json.dumps(OUT, indent=1, ensure_ascii=False))
print(json.dumps(OUT, indent=1, ensure_ascii=False)[:200])
