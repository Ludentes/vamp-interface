"""Probe 3: modal/vamp harmony, blues AAB form, keys and modes, harmonic rhythm of vamps, through the staged validators
and the scorer. Run from the repo root:
    CUDA_VISIBLE_DEVICES= nice -n 15 .venv-music/bin/python -I exp_output/composer_fundamentals/probes/p3_form_modal.py
Writes p3_form_modal.json next to this file. Read-only against production code.
"""
import json
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from scripts.music_spec import score_spec, staged  # noqa: E402
from scripts.music_spec.spec import Note, Spec, parse_chord  # noqa: E402

OUT = {}
TMP = Path(tempfile.mkdtemp(prefix="cf_probe3_"))


def lyr(text, name):
    p = TMP / name
    p.write_text("lang: en\n" + text, encoding="utf-8")
    return staged.facts(p)


# ---- blues AAB: line 2 repeats line 1's words over IV7 -> I7; line 3 answers over V7 -> I7 ---------------------
AAB = lyr("[verse]\nI w+oke up th+is m+orn-ing,\nI w+oke up th+is m+orn-ing,\nThe s+un was g+one a-w+ay.\n", "aab.en.txt")
plan = {"meter": "4/4", "key": "C", "bpm": 90, "climax_line": 3,
        "lines": [{"bars": 4, "group": "A"}, {"bars": 4, "group": "A'"}, {"bars": 4, "group": "B"}]}
OUT["blues_aab_plan"] = staged.validate_plan(AAB, {"plan": plan})
har = {"lines": [{"chords": "C7 | F7 | C7 | C7", "cadence": "PC"},
                 {"chords": "F7 | F7 | C7 | C7", "cadence": "PC"},
                 {"chords": "G7 | F7 | C7 | G7", "cadence": "HC"}]}
OUT["blues_aab_harmony_A_Aprime"] = staged.validate_harmony(AAB, {"plan": plan, "harmony": har})
har2 = {"lines": har["lines"][:2] + [{"chords": "G7 | F7 | C7 | C7", "cadence": "PC"}]}
OUT["blues_aab_harmony_ending_on_I7_via_IV7"] = staged.validate_harmony(AAB, {"plan": plan, "harmony": har2})
OUT["blues_aab_note"] = ("line 2 repeats line 1's melody over different chords (I7 -> IV7): the group rule allows a "
                         "primed variant to change only its last bar")

# ---- modal vamp (minor, Dorian colour) -------------------------------------------------------------------------
V4 = lyr("[verse]\nThe l+ight is l+ow,\nThe n+ight is l+ong,\nThe r+oad is c+old,\nThe w+ind is str+ong.\n", "v4.en.txt")
vplan = {"meter": "4/4", "key": "Fm", "bpm": 112, "climax_line": 3,
         "lines": [{"bars": 2, "group": "A"}, {"bars": 2, "group": "A'"}, {"bars": 2, "group": "B"}, {"bars": 2, "group": "B'"}]}
OUT["modal_plan_key_names"] = {}
for k in ("Fm", "F dorian", "Fdor", "F mixolydian"):
    p = dict(vplan, key=k)
    OUT["modal_plan_key_names"][k] = staged.validate_plan(V4, {"plan": p})
vamp = {"lines": [{"chords": "Fm7 | Fm7", "cadence": "PAC"}, {"chords": "Fm7 | Bb7", "cadence": "HC"},
                  {"chords": "Dbmaj7 | Dbmaj7", "cadence": "PC"}, {"chords": "Bb7 | Fm7", "cadence": "PC"}]}
OUT["modal_vamp_harmony (i7 vamp, Dorian IV7, bVI)"] = staged.validate_harmony(V4, {"plan": vplan, "harmony": vamp})
vamp2 = {"lines": [{"chords": "Fm7 | Fm7", "cadence": "HC"}, {"chords": "Fm7 | Bb7", "cadence": "HC"},
                   {"chords": "Db7 | Db7", "cadence": "HC"}, {"chords": "C7 | Fm7", "cadence": "PAC"}]}
OUT["modal_vamp_harmony with a V7-i at the end"] = staged.validate_harmony(V4, {"plan": vplan, "harmony": vamp2})


# ---- scorer on a vamp: harmonic rhythm, cadence, in-key with the Dorian 6th --------------------------------------
def mk(key, chords, mel, bars):
    sp = Spec("v", 112, key, [(4.0 * i, 4.0, (4, 4)) for i in range(bars)], [Note(o, p, d, "la", 0) for o, p, d in mel],
              [parse_chord(t, s) for t, s in chords], [], None, "", "common_practice")
    sp.key_changes = 0
    g = score_spec.gates(sp)
    return {"G3_key": g["G3_key"], **{k: round(v, 3) for k, v in score_spec.harmony_scores(sp).items()},
            "key_drift": round(score_spec.held_out_scores(sp)["key_drift"], 3)}


# F Dorian melody (D natural = Dorian 6th) over a 4-bar Fm7 vamp then Bb7
dor_mel = [(0, 65, 2), (2, 68, 2), (4, 70, 2), (6, 74, 2), (8, 72, 4), (12, 74, 2), (14, 72, 2), (16, 70, 4),
           (20, 68, 2), (22, 65, 2), (24, 74, 4), (28, 72, 4)]
OUT["scores_dorian_vamp"] = mk("Fm", [(0, "Fm7"), (16, "Bb7"), (24, "Fm7")], dor_mel, 8)
OUT["scores_one_chord_per_4_bars"] = mk("Fm", [(0, "Fm7"), (16, "Db7"), (32, "Fm7")],
                                        [(4 * i, 65 + (i % 3) * 3, 4) for i in range(12)], 12)

Path(__file__).with_suffix(".json").write_text(json.dumps(OUT, indent=1, ensure_ascii=False))
print(json.dumps(OUT, indent=1, ensure_ascii=False))

# ---- follow-up: lines whose cadence chords are distinct, to reach the group rule -------------------------------
har3 = {"lines": [{"chords": "C7 | F7 | C7 | F7 C7", "cadence": "PC"},
                  {"chords": "F7 | F7 | C7 | F7 C7", "cadence": "PC"},
                  {"chords": "G7 | F7 | C7 | G7 C7", "cadence": "PAC"}]}
OUT["blues_aab_group_rule"] = staged.validate_harmony(AAB, {"plan": plan, "harmony": har3})
OUT["held_tonic_after_cadence (G7 C | C)"] = staged.validate_harmony(
    V4, {"plan": dict(vplan, key="C"), "harmony": {"lines": [{"chords": "C | G", "cadence": "HC"},
                                                             {"chords": "C | G7 C", "cadence": "PAC"},
                                                             {"chords": "C | G", "cadence": "HC"},
                                                             {"chords": "G7 C | C", "cadence": "PAC"}]}})
Path(__file__).with_suffix(".json").write_text(json.dumps(OUT, indent=1, ensure_ascii=False))
print(OUT["blues_aab_group_rule"], OUT["held_tonic_after_cadence (G7 C | C)"])
