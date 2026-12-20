"""Probes for listening_pack.py: blindness leaks, rating parsing, path handling."""
import csv, json, sys, tempfile, traceback
from pathlib import Path
REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
import numpy as np
from scripts.music_spec import listening_pack as lp
from scripts.music_spec.render_preview import render
from scripts.music_spec.score_spec import score
from scripts.music_spec.spec import load_draft

print("--- register after transpose_to_range (is it the same for every draft?)")
for d in sorted((REPO / "data/song_spec/drafts").glob("*/*.abc")):
    s = load_draft(d); r = score(s); t = r.get("transpose_to_range")
    ps = [n.pitch + (t or 0) for n in s.notes]
    print(f"{d.parent.name:8s}/{d.stem:6s} transpose={t} median_pitch={np.median(ps):.0f} range={min(ps)}-{max(ps)} "
          f"seconds={s.seconds(s.bars[-1][0]+s.bars[-1][1]):.1f} bpm={s.bpm} key={s.key}")

print("--- transpose_to_range None (range wider than the voice) -> render")
s = load_draft(REPO / "data/song_spec/drafts/claude/en_A.abc")
s.notes[0].pitch -= 30
t = score(s).get("transpose_to_range", 0)
print("transpose_to_range =", t)
try:
    render(s, t); print("render ok")
except Exception as e:
    print("render RAISES", repr(e))

tmp = Path(tempfile.mkdtemp(dir=REPO / "exp_output/song_spec/review/repro-studio"))
lp.PACKS = tmp / "packs"; lp.APPROVALS = tmp / "approvals.json"
drafts = [str(REPO / "data/song_spec/drafts/claude/en_A.abc"), str(REPO / "data/song_spec/drafts/kimi/en_C.abc")]
out = lp.build(drafts, "t", seed=1)
print("--- pack dir contents (rater's view):", sorted(p.name for p in out.iterdir()))

print("--- 'y' with the score left empty")
rows = list(csv.reader(open(out / "ratings.csv")))
rows[1][1:3] = ["y", ""]; rows[2][1:3] = ["Y ", " 4 "]
csv.writer(open(out / "ratings.csv", "w", newline="")).writerows(rows)
rec = lp.approve("t", 3)
print(json.dumps(rec, indent=0))

print("--- rebuilding the same pack name after ratings were filled")
rows = list(csv.reader(open(out / "ratings.csv")))
print("before:", rows[1:])
lp.build(drafts, "t", seed=1)
print("after :", list(csv.reader(open(out / "ratings.csv")))[1:])

print("--- score '4.5'")
rows[1][1:3] = ["y", "4.5"]
csv.writer(open(out / "ratings.csv", "w", newline="")).writerows(rows)
try:
    lp.approve("t", 3)
except Exception as e:
    print("approve RAISES", repr(e))

print("--- is_approved on a draft outside REPO")
outside = Path(tempfile.mkdtemp()) / "en_A.abc"
outside.write_text((REPO / "data/song_spec/drafts/claude/en_A.abc").read_text())
try:
    print(lp.is_approved(outside))
except Exception as e:
    print("is_approved RAISES", repr(e))
