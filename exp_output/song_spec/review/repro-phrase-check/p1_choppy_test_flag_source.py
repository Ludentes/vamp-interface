"""Shows which flag makes test_phrase_check_flags_choppy_lines_against_real_songs pass: the 'bars' fragment flag, not the short-final-note flag."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from scripts.music_spec.compose import build
from scripts.music_spec.spec import from_abc, attach_sidecar
from scripts.music_spec.phrase_check import check, from_spec, load_calibration


def lead(body, key="C", meter="4/4"):
    abc, side = build(f"meter: {meter}\nkey: {key}\nbpm: 60\nlyrics: x.txt\n" + body)
    return attach_sidecar(from_abc(abc), side, None)


cal = load_calibration()
choppy = lead("% verse\nchords: C | G\na:E4:2 b:G4:2 c:A4:2 d:F4:1 e:B4:1\n"
              "f:C5:1 g:D5:1 h:G4:1 i:A4:1 j:F4:1 k:B4:1 ~:2\n")
choppy.notes[4].line = 0
for n in choppy.notes[5:]:
    n.line = 1
r = check(from_spec(choppy, "choppy"), cal)
p = r["phrases"][0]
print({k: p[k] for k in ("final_held_beats", "final_vs_median", "bars", "final_strong", "final_degree")})
print("cal:", {k: cal[k] for k in ("final_held_beats", "final_vs_median", "bars")})
for f in p["flags"]:
    print("FLAG:", f[:90])
print("final_held_beats flag fired:", any(f.startswith("the line's last note is short") for f in p["flags"]))
print("findings:", r["findings"])
