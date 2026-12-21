"""Probe: does music21 already cover the fundamentals audit's failing cases?
Run: CUDA_VISIBLE_DEVICES= nice -n 15 uv run --no-project --with music21 python -I p1_music21_audit_cases.py
Writes p1_music21_audit_cases.json next to this file."""
import json, sys, pathlib, traceback
import music21
from music21 import roman, chord, key, meter, note, stream, duration, scale, harmony, analysis, pitch
out = {"music21": music21.__version__, "cases": []}

def case(name, fn):
    try:
        got, ok = fn()
    except Exception as e:
        got, ok = f"ERROR {type(e).__name__}: {e}", False
    out["cases"].append({"case": name, "pass": ok, "got": got}); print(("PASS" if ok else "FAIL"), name, "->", got)

C = key.Key("C"); cm = key.Key("c")
# Chromatic harmony: function of a chord given its key
case("V7/V from chord D-F#-A-C in C (romanNumeralFromChord)",
     lambda: (lambda rn: (rn.figure, rn.figure in ("V7/V",)))(roman.romanNumeralFromChord(chord.Chord("D4 F#4 A4 C5"), C)))
def v_of_v_pref():
    rn = roman.romanNumeralFromChord(chord.Chord("D4 F#4 A4 C5"), C, preferSecondaryDominants=True)
    return rn.figure, rn.figure == "V7/V"
case("V7/V with preferSecondaryDominants=True", v_of_v_pref)
def v_of_v_parse():
    rn = roman.RomanNumeral("V7/V", C)
    return dict(pitches=[p.nameWithOctave for p in rn.pitches], secondary=rn.secondaryRomanNumeral.figure,
                secondaryKey=str(rn.secondaryRomanNumeralKey)), rn.root().name == "D" and rn.secondaryRomanNumeralKey.tonic.name == "G"
case("parse V7/V in C: target key G", v_of_v_parse)
case("V/vi from E-G#-B in C", lambda: (lambda rn: (rn.figure, rn.figure.startswith("V/vi") or rn.figure.startswith("V/VI") ))(roman.romanNumeralFromChord(chord.Chord("E4 G#4 B4"), C, preferSecondaryDominants=True)))
case("bVI (borrowed) from Ab-C-Eb in C", lambda: (lambda rn: (rn.figure, rn.figure in ("bVI", "♭VI")))(roman.romanNumeralFromChord(chord.Chord("Ab3 C4 Eb4"), C)))
case("Neapolitan from Db-F-Ab (first inversion) in C", lambda: (lambda rn: (rn.figure, rn.figure in ("N6", "bII6", "♭II6")))(roman.romanNumeralFromChord(chord.Chord("F3 Ab3 Db4"), C)))
def ger():
    c = chord.Chord("Ab3 C4 Eb4 F#4")
    rn = roman.romanNumeralFromChord(c, C)
    return dict(figure=rn.figure, isGermanAugmentedSixth=c.isGermanAugmentedSixth(), rnIsAug6=rn.isAugmentedSixth()), c.isGermanAugmentedSixth() and "Ger" in rn.figure
case("German sixth Ab-C-Eb-F# in C recognised", ger)
def ger_res():
    from music21 import voiceLeading
    # outer voices Ab3->G3 (bass) and F#4->G4 (top): proper resolution is outward to the octave
    vlq = voiceLeading.VoiceLeadingQuartet(note.Note("F#4"), note.Note("G4"), note.Note("Ab3"), note.Note("G3"), analyticKey=C)
    r = dict(parallelFifth=vlq.parallelFifth(), parallelOctave=vlq.parallelOctave(), outward=vlq.outwardContraryMotion(),
             contrary=vlq.contraryMotion())
    return r, (not r["parallelOctave"]) and r["contrary"]
case("German sixth resolution: outer voices outward, no parallels flagged", ger_res)
def ger_fifths():
    from music21 import voiceLeading
    vlq = voiceLeading.VoiceLeadingQuartet(note.Note("Eb4"), note.Note("D4"), note.Note("Ab3"), note.Note("G3"), analyticKey=C)
    return dict(parallelFifth=vlq.parallelFifth()), vlq.parallelFifth()
case("German sixth to V: Mozart fifths Ab-Eb -> G-D flagged (a real rule, detects it)", ger_fifths)
def picardy():
    rn = roman.romanNumeralFromChord(chord.Chord("C4 E4 G4"), cm)
    from music21.analysis import harmonicFunction as hf
    fn = hf.romanToFunction(rn)
    return dict(figure=rn.figure, function=str(fn)), rn.figure in ("I",) and "T" in str(fn).upper()
case("Picardy third: C major chord in c minor is I with tonic function", picardy)
def ctdim():
    rn = roman.romanNumeralFromChord(chord.Chord("D#4 F#4 A4 C5"), C)
    return rn.figure, True  # report only
case("common-tone dim7 D#-F#-A-C in C (report the label)", ctdim)
def tritone():
    rn = roman.romanNumeralFromChord(chord.Chord("Db4 F4 Ab4 Cb5"), C)
    return rn.figure, True
case("tritone substitute Db7 in C (report the label)", tritone)
def cs():
    cs = harmony.ChordSymbol("G7b9"); cs2 = harmony.ChordSymbol("Cm7b5"); cs3 = harmony.ChordSymbol("F7#11")
    return [ [p.name for p in x.pitches] for x in (cs, cs2, cs3)], True
case("chord symbols G7b9, Cm7b5, F7#11 parse", cs)
# Modes
def fdorian():
    k = key.Key("F", "dorian")
    iv = roman.RomanNumeral("IV", k)
    return dict(key=str(k), scale=[p.name for p in k.getPitches()], IV=[p.name for p in iv.pitches]), [p.name for p in iv.pitches] == ["B-", "D", "F"]
case("key F dorian; IV in F dorian is Bb major", fdorian)
def modes_all():
    got = {}
    for m in ("ionian","dorian","phrygian","lydian","mixolydian","aeolian","locrian"):
        got[m] = "".join(p.name for p in key.Key("C", m).getPitches()[:7])
    return got, True
case("all seven church modes as Key", modes_all)
def scales_extra():
    s = {}
    for cls in ("HarmonicMinorScale","MelodicMinorScale","WholeToneScale","OctatonicScale","ChromaticScale"):
        s[cls] = hasattr(scale, cls)
    s["Pentatonic class"] = any("Pentatonic" in n for n in dir(scale)); s["Blues class"] = any("Blues" in n for n in dir(scale))
    return s, s["HarmonicMinorScale"]
case("other scale classes present (pentatonic/blues?)", scales_extra)
def blues_share():
    # melody over C blues: C Eb F F# G Bb ; in-key share relative to C major vs C blues scale built as ConcreteScale
    mel = "C5 Eb5 F5 F#5 G5 Bb4 C5 Eb5 C5 G4".split()
    blues = scale.ConcreteScale(pitches=["C4","E-4","F4","F#4","G4","B-4"])
    bl = {p.name for p in blues.getPitches("C4","C5")} | {"G-"}
    maj = {p.name for p in C.getPitches()}
    share_maj = sum(pitch.Pitch(n).name in maj for n in mel)/len(mel)
    share_bl = sum(pitch.Pitch(n).name in bl or pitch.Pitch(n).getEnharmonic().name in bl for n in mel)/len(mel)
    return dict(share_in_C_major=share_maj, share_in_C_blues_ConcreteScale=share_bl), share_bl == 1.0
case("blues in-key share with a user ConcreteScale (blues scale)", blues_share)
def dorian_share():
    mel = "F4 Ab4 Bb4 C5 D5 Eb5 C5 Ab4 F4".split()
    fd = {p.name for p in key.Key("F","dorian").getPitches()}; fm = {p.name for p in key.Key("f").getPitches()}
    a = sum(pitch.Pitch(n).name in fd for n in mel)/len(mel); b = sum(pitch.Pitch(n).name in fm for n in mel)/len(mel)
    return dict(share_F_dorian=a, share_f_minor=b), a == 1.0
case("Dorian vamp melody in-key share (F dorian vs f minor)", dorian_share)
# Meter
def bs(ts, offsets):
    m = stream.Measure(); m.timeSignature = meter.TimeSignature(ts)
    res = []
    for o in offsets:
        n = note.Note("C4", quarterLength=0.5); m.insert(o, n)
    for n in m.notes: res.append((n.offset, n.beatStrength))
    return res
def five():
    r = bs("3+2/4", [0,1,2,3,4]); s = [x[1] for x in r]
    return dict(ts="3+2/4", strengths=r), s[0] == 1.0 and s[3] > s[1] and s[3] > s[2] and s[3] > s[4]
case("5/4 as 3+2: beat 4 is a secondary strong beat", five)
def five_plain():
    r = bs("5/4", [0,1,2,3,4]); return dict(ts="5/4", strengths=r), True
case("plain 5/4 default grouping (report)", five_plain)
def seven():
    r = bs("2+2+3/8", [0,1,2,2.5,3]); s = dict((o,v) for o,v in r)
    return dict(ts="2+2+3/8", strengths=r), s[0]==1.0 and s[1] > s[2.5] and s[2] > s[2.5]
case("7/8 as 2+2+3: group starts (0,1,2 quarters) stronger than inside", seven)
def sixeight():
    r = bs("6/8", [0,0.5,1,1.5,2,2.5]); s = dict(r)
    return dict(strengths=r), s[1.5] > s[0.5] and s[1.5] > s[1]
case("6/8 compound: dotted-quarter beat 2 stronger than eighths", sixeight)
# Rhythm values
def triplets():
    m = stream.Measure(); m.timeSignature = meter.TimeSignature("4/4")
    for _ in range(3):
        n = note.Note("C4"); n.duration = duration.Duration(2/3); m.append(n)
    n = note.Note("D4", quarterLength=2); m.append(n)
    return dict(offsets=[float(x.offset) for x in m.notes], tuplets=[str(x.duration.tuplets) for x in m.notes][:1],
                bar_full=float(m.duration.quarterLength)), abs(m.duration.quarterLength - 4) < 1e-9
case("quarter-note triplets in 4/4 (exact fractions)", triplets)
def pickup():
    s = stream.Part(); m0 = stream.Measure(number=0); m0.timeSignature = meter.TimeSignature("4/4")
    m0.append(note.Note("G4", quarterLength=1)); m0.paddingLeft = 3
    m1 = stream.Measure(number=1); m1.append(note.Note("C5", quarterLength=4)); s.append([m0, m1])
    n = m0.notes[0]
    return dict(pickup_beat=float(n.beat), beatStrength=n.beatStrength), float(n.beat) == 4.0
case("pickup bar (anacrusis): the upbeat note sits on beat 4", pickup)
# Key finding and modulation
def modulation():
    p = stream.Part()
    prog = ["C4 E4 G4", "F4 A4 C5", "G3 B3 D4 F4", "C4 E4 G4", "A3 C4 E4", "D4 F#4 A4", "G3 B3 D4", "D4 F#4 A4 C5", "G3 B3 D4", "C4 E4 G4", "D4 F#4 A4 C5", "G3 B3 D4"]
    for ch in prog:
        p.append(chord.Chord(ch, quarterLength=4))
    from music21.analysis import windowed, discrete
    wa = windowed.WindowedAnalysis(p.flatten(), discrete.KrumhanslSchmuckler())
    sol, colors = wa.analyze(16, windowType="noOverlap")
    keys = [str(x[0]) + " " + str(x[1]) for x in sol]
    whole = str(p.analyze("key"))
    return dict(window_keys_per_4_bars=keys, whole=whole), any("G" in k.split()[0] for k in keys[1:]) and keys[0].startswith("C")
case("modulation C -> G detected by windowed Krumhansl key finding", modulation)
def rn_on_our_draft():
    path = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else None
    if not path or not path.exists(): return "no draft given", False
    sc = music21.converter.parse(str(path))
    k = sc.analyze("key")
    cs = [c for c in sc.recurse().getElementsByClass(harmony.ChordSymbol)]
    figs = []
    for c in cs[:40]:
        try:
            figs.append((c.figure, roman.romanNumeralFromChord(chord.Chord(c.pitches), k, preferSecondaryDominants=True).figure))
        except Exception as e:
            figs.append((c.figure, f"ERR {e}"))
    return dict(draft=path.name, key=str(k), n_chord_symbols=len(cs), roman=figs), len(cs) > 0
case("Roman-numeral analysis of one of our drafts' chord symbols", rn_on_our_draft)
def quarter_tone():
    a = pitch.Pitch("C~4"); b = pitch.Pitch("C4"); b.microtone = 50
    return dict(c_quarter_sharp_ps=a.ps, microtone_ps=b.ps), a.ps == 60.5 and b.ps == 60.5
case("quarter-tone pitches (side benefit for the microtonal branch)", quarter_tone)
def blues_weighted():
    s = scale.WeightedHexatonicBlues("C")
    return [p.name for p in s.getPitches("C4", "C5")], True
case("music21 WeightedHexatonicBlues scale (report)", blues_weighted)
pathlib.Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1, default=str))
