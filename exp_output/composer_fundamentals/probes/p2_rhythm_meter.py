"""Probe 2: weak-beat rhythm and meters through the plan/rhythm validators, the Spec weights, the scorers, the lead-sheet
formatter and the renderer entry. Run from the repo root:
    CUDA_VISIBLE_DEVICES= nice -n 15 .venv-music/bin/python -I exp_output/composer_fundamentals/probes/p2_rhythm_meter.py
Writes p2_rhythm_meter.json next to this file. Read-only against production code.
"""
import json
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from scripts.music_spec import score_spec, staged, styles  # noqa: E402
from scripts.music_spec.compose import build  # noqa: E402
from scripts.music_spec.spec import Note, Spec, from_abc, parse_chord  # noqa: E402

OUT = {}
TMP = Path(tempfile.mkdtemp(prefix="cf_probe_"))

# ---- 1. beat-weight grids: staged.weight (eighths) vs Spec.metric_weight (quarters), per meter -----------------
grids = {}
for meter in ("2/4", "3/4", "4/4", "6/8", "12/8", "5/4", "7/8", "7/4", "9/8"):
    n, d = map(int, meter.split("/"))
    bar_q = 4 * n / d
    sp = Spec("g", 100, "C", [(0.0, bar_q, (n, d))], [], [], [])
    spec_w = [round(sp.metric_weight(k * 0.25), 3) for k in range(int(bar_q * 4))]  # sixteenths
    try:
        st_w = [styles.weight(k * 0.5, meter) for k in range(int(bar_q * 4))]
    except Exception as e:
        st_w = "EXC " + repr(e)[:80]
    grids[meter] = {"spec_metric_weight_per_16th": spec_w, "staged_weight_per_16th": st_w,
                    "spec_beat_length_q": sp.beat_length((n, d)),
                    "staged_beat_eighths": staged.beat_eighths(meter) if meter in styles.METERS else None}
OUT["weight_grids"] = grids


# ---- 2. validate_plan: meters accepted -------------------------------------------------------------------------
def lyr(text, name="probe.en.txt"):
    p = TMP / name
    p.write_text("lang: en\n[verse]\n" + text, encoding="utf-8")
    return staged.facts(p)


L2 = lyr("The l+ight is l+ow,\nThe n+ight is l+ong.\n")
plan_meters = {}
for meter in ("2/4", "3/4", "4/4", "6/8", "12/8", "5/4", "7/8", "7/4", "9/8"):
    for style in ("common_practice", "electro_swing"):
        a = {"plan": {"meter": meter, "key": "C", "bpm": 120, "climax_line": 1,
                      "lines": [{"bars": 2, "group": "A"}, {"bars": 2, "group": "A'"}]}, "style": style}
        try:
            plan_meters[f"{meter} {style}"] = staged.validate_plan(L2, a)
        except Exception as e:
            plan_meters[f"{meter} {style}"] = ["EXC " + repr(e)[:160]]
OUT["validate_plan_meters"] = plan_meters

# ---- 3. validate_rhythm: syncopation vocabulary on a 4-line song --------------------------------------------
LYR4 = "The l+ight is l+ow,\nThe n+ight is l+ong,\nThe r+oad is c+old,\nThe w+ind is str+ong.\n"
L4 = lyr(LYR4, "four.en.txt")
STRAIGHT = "~2 2 2 2 | 6 ~2"


def rhythm(r1, style="common_practice", meter="4/4", bars=2, bpm=100, others=STRAIGHT, lines=None):
    lines = lines or L4
    a = {"plan": {"meter": meter, "key": "C", "bpm": bpm, "climax_line": 1,
                  "lines": [{"bars": bars, "group": g} for g in "ABCD"]},
         "rhythm": {"lines": [{"rhythm": r1}] + [{"rhythm": others}] * 3}, "style": style}
    try:
        return staged.validate_rhythm(lines, a)
    except Exception as e:
        return ["EXC " + repr(e)[:200]]


import dataclasses  # noqa: E402
PUSHY = dataclasses.replace(styles.COMMON_PRACTICE, name="probe_push", push_offsets=(1.0, 0.5), max_push_share=1.0,
                            meters=frozenset(styles.METERS), min_syllable_s=0.11)
styles.STYLES["probe_push"] = PUSHY  # a probe-only profile: common practice plus pushes in every meter
L_LONG = lyr("The c+i-ty was m+o-ving and n+o-bo-dy sl+ept,\n" * 4, "long.en.txt")
FUNK = "~1.5 0.5 1 0.5 0.5 1 0.5 0.5 0.5 0.5 0.5 8.5"  # the1.5 ci2 ty3 was3.5 mo4 ving5 and5.5 no6 bo6.5 dy7 slept7.5
RAP = "~2 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 0.5 9"  # ci2.5 mo4 no5.5 slept7 held over 8
SIX8 = "~2 1 2 1 | 6"
THREE4 = "~2 2 1 1 | 6"
RH = {
    "straight on-beat reference": dict(r1="~2 2 2 2 | 6 ~2"),
    "eighth anticipation of beat 3 (light at 3, held over 4)": dict(r1="~2 1 3 2 | 6 ~2"),
    "eighth anticipation, electro_swing": dict(r1="~2 1 3 2 | 6 ~2", style="electro_swing", bpm=122),
    "sixteenth anticipation (light at 3.5 held over 4)": dict(r1="~2 1.5 2.5 2 | 6 ~2"),
    "sixteenth anticipation, electro_swing": dict(r1="~2 1.5 2.5 2 | 6 ~2", style="electro_swing", bpm=122),
    "anticipated downbeat over the barline (low at 7, tied)": dict(r1="~2 2 2 1 7 ~2"),
    "anticipated downbeat over the barline, electro_swing": dict(r1="~2 2 2 1 7 ~2", style="electro_swing", bpm=122),
    "offbeat phrase start (the at the and of 1)": dict(r1="~1 3 2 2 | 6 ~2"),
    "delayed entry (two beats of rest)": dict(r1="~4 2 1 1 | 6 ~2"),
    "stresses on beats 2 and 4 (backbeat-placed)": dict(r1="~1 1 2 2 10"),
    "tresillo-shaped onsets 3 and 6 (light at 3 held to 6)": dict(r1="~2 1 3 2 | 8"),
    "tresillo-shaped, electro_swing": dict(r1="~2 1 3 2 | 8", style="electro_swing", bpm=122),
    "funk 16ths, 11 syllables (x/xx/xx/xx/), 7 sixteenths": dict(r1=FUNK, lines=L_LONG, others=FUNK, bpm=100),
    "funk 16ths, probe style with pushes": dict(r1=FUNK, lines=L_LONG, others=FUNK, bpm=100, style="probe_push"),
    "rap flow, sixteenths, stresses on e and a": dict(r1=RAP, lines=L_LONG, others=RAP, bpm=90),
    "rap flow, probe style with pushes": dict(r1=RAP, lines=L_LONG, others=RAP, bpm=90, style="probe_push"),
    "6/8 reference": dict(r1=SIX8, meter="6/8", others=SIX8),
    "6/8 anticipation of beat 2 by an eighth, common practice": dict(r1="~1 1 3 1 | 6", meter="6/8", others=SIX8),
    "6/8 anticipation of beat 2 by an eighth, probe style with pushes": dict(r1="~1 1 3 1 | 6", meter="6/8",
                                                                            others=SIX8, style="probe_push"),
    "3/4 reference": dict(r1=THREE4, meter="3/4", others=THREE4),
    "6/8 line read as 3/4 (hemiola: stresses at eighths 2 and 4)": dict(r1="~1 1 2 2 | 6", meter="6/8", others=SIX8),
    "triplet eighths in 4/4 (2/3 of an eighth)": dict(r1="~2 0.6667 0.6667 0.6666 3 | 6 ~2"),
}
OUT["validate_rhythm"] = {k: rhythm(**v) for k, v in RH.items()}

# pickup / anacrusis: line 2's first syllable sung at the end of line 1's bars. The rhythm format counts syllables per
# line, so the pickup can only live in line 1's rhythm as an extra syllable, which fails the count.
OUT["anacrusis_line_pickup"] = rhythm("~2 2 2 2 | 4 ~2 2")

# rhythm_feasible: which stress patterns fit in 1 bar of 4/4 with and without pushes
feas = {}
for pat in ("x/x/", "xx//", "/x/x", "x/xx/", "//x/"):
    st = tuple(c == "/" for c in pat)
    feas[pat] = {"common_practice": staged.rhythm_feasible(st, "4/4", 1, 4, 0.8, 0.2),
                 "pushes": staged.rhythm_feasible(st, "4/4", 1, 4, 0.8, 0.2, (1.0, 0.5))}
OUT["rhythm_feasible_1bar"] = feas


# ---- 4. scorer: syncopation score and stress fit for syncopated lines (Spec level) ----------------------------
def mk(notes, meter=(4, 4), bars=2, style="common_practice"):
    n, d = meter
    bq = 4 * n / d
    sp = Spec("s", 100, "C", [(i * bq, bq, meter) for i in range(bars)],
              [Note(o, 60, du, "la", 0) for o, du in notes], [parse_chord(0, "C")], [], None, "", style)
    sp.key_changes = 0
    return score_spec.rhythm_scores(sp)


OUT["rhythm_scores"] = {
    "straight quarters": mk([(0, 1), (1, 1), (2, 1), (3, 1), (4, 4)]),
    "anticipations every bar (and of 4 tied)": mk([(0, 1), (1, 1), (2, 1), (3.5, 1.5), (5, 3)]),
    "heavy 16th syncopation": mk([(0, .75), (.75, .75), (1.5, .75), (2.25, .75), (3, .5), (3.5, 1), (4.5, 3.5)]),
}

# ---- 5. lead sheet formatter and ABC for each meter ---------------------------------------------------------
lead_out = {}
for meter, events in (("3/4", "la:C4:6 la:D4:6"), ("6/8", "la:C4:3 la:D4:3 la:E4:6"), ("5/4", "la:C4:6 la:D4:4 la:E4:10"),
                      ("7/8", "la:C4:4 la:D4:3 la:E4:7"), ("7/4", "la:C4:8 la:D4:6 la:E4:14"),
                      ("9/8", "la:C4:4 la:D4:5 la:E4:9")):
    text = f"meter: {meter}\nkey: C\nbpm: 100\nlyrics: x\n% verse\nchords: C | G\n{events}\n"
    try:
        abc, side = build(text)
        sp = from_abc(abc)
        lead_out[meter] = {"ok": True, "bars": [list(b[:2]) + [list(b[2])] for b in sp.bars][:2],
                           "weights_q": [round(sp.metric_weight(k * 0.5), 3) for k in range(int(sp.bars[0][1] * 2))]}
    except Exception as e:
        lead_out[meter] = {"ok": False, "error": repr(e)[:200]}
OUT["compose_build_meters"] = lead_out

# mixed meters inside one lead sheet: the header takes one meter
OUT["compose_mixed_meter_header"] = "lead header regex takes one 'meter:' line; later ones overwrite (see compose.parse_lead)"

# ---- 6. renderer entry: build_song on a 3/4 and a 6/8 draft --------------------------------------------------
from scripts.music_spec.lyrics import load_lyrics  # noqa: E402
from scripts.music_spec.spec import attach_sidecar  # noqa: E402
from scripts.music_symbolic.score import build_song  # noqa: E402

lp = TMP / "two.en.txt"
lp.write_text("lang: en\n[verse]\nThe l+ight is l+ow,\nThe n+ight is l+ong.\n", encoding="utf-8")
rend = {}
for meter, ev in (("3/4", "the:E4:2 light:G4:2 is:F4:2 | low:E4:4 ~:2\nthe:D4:2 night:F4:2 is:E4:2 | long:C4:4 ~:2"),
                  ("6/8", "the:E4:1 light:G4:2 is:F4:3 | low:E4:4 ~:2\nthe:D4:1 night:F4:2 is:E4:3 | long:C4:4 ~:2"),
                  ("4/4", "~:2 the:E4:2 light:G4:2 is:F4:2 | low:E4:6 ~:2\n~:2 the:D4:2 night:F4:2 is:E4:2 | long:C4:6 ~:2")):
    text = f"meter: {meter}\nkey: C\nbpm: 90\nlyrics: {lp}\n% verse\nchords: C | G | G7 | C\n{ev.replace(' | ', ' ')}\n"
    try:
        abc, side = build(text)
        sp = from_abc(abc)
        attach_sidecar(sp, side, load_lyrics(lp))
        song = build_song(sp)
        rend[meter] = {"ok": True, "bars": len(song.spec.bars)}
    except Exception as e:
        rend[meter] = {"ok": False, "error": repr(e)[:200]}
OUT["render_build_song"] = rend

Path(__file__).with_suffix(".json").write_text(json.dumps(OUT, indent=1, ensure_ascii=False))
print("ok", TMP)
