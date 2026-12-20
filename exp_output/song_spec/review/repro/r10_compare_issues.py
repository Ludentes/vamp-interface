# Shows: (a) compare.summary crashes on a score_spec result for an unparseable draft (no "seconds" key);
# (b) onset_f1 is asymmetric and phase-sensitive (absolute onsets, greedy nearest, tolerance from note duration), unlike D.1 interval F1.
import sys, json, glob; sys.path.insert(0, ".")
from scripts.music_spec import score_spec, compare
from scripts.music_spec.spec import load_draft, Spec, Note
import tempfile, os, pathlib
d = pathlib.Path("exp_output/song_spec/review/repro/tmp_r10"); d.mkdir(exist_ok=True)
(d / "broken.abc").write_text("X:1\nT:\nnot abc\n")
out = d / "res.json"
score_spec.main([str(d / "broken.abc"), "data/song_spec/reference/silent_night.abc", "--out", str(out)])
res = json.loads(out.read_text())["results"]
try:
    print(compare.summary(res))
except Exception as e:
    print("(a) compare.summary raised", type(e).__name__, e)
# (b) identical rhythm, one melody starts with an extra pickup note: everything shifts
def mk(onsets, durs):
    return Spec("x", 60, "C", [(0.0, 64.0, (4, 4))], [Note(t, 60, d) for t, d in zip(onsets, durs)], [])
a = mk([0, 1, 2, 3, 4, 5, 6, 7], [1] * 8)
b = mk([0, 0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5], [0.5] + [1] * 8)   # same IOIs after a pickup
print("(b) onset_f1(a,b) =", round(compare.onset_f1(a, b), 3), " onset_f1(b,a) =", round(compare.onset_f1(b, a), 3),
      "; IOI sequences share 7 of 7 intervals of 1.0")
c = mk([0, 1, 2], [1, 1, 1]); e = mk([0, 1.1, 2], [0.25, 0.25, 0.25])
print("(b) asymmetry from per-note tolerance: f1(c,e) =", round(compare.onset_f1(c, e), 3), " f1(e,c) =", round(compare.onset_f1(e, c), 3))
