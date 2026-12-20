"""Shows render_preview.sing leaving samples of its np.empty pitch array unwritten when a note starts a hair (<1e-6 quarter) after the previous note ends; the garbage then propagates through the glide filter (NaN here) to the rest of the line. Also scans the real drafts for such gaps."""
import glob
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from scripts.music_spec import render_preview as rp
from scripts.music_spec.spec import Note, Spec, load_draft

SR = rp.SR
d1 = (1001 - 0.01) / SR          # note 1 ends just before sample 1001
o2 = (1001 + 0.01) / SR          # note 2 starts just after: 4.5e-7 quarters later, so same breath
spec = Spec("gap", 60, "C", [(0.0, 4.0, (4, 4))], [Note(0.0, 60, d1, "a", 0), Note(o2, 62, 0.5, "b", 0)], [])
_empty = np.empty
np.empty = lambda shape, *a, **k: np.full(shape, np.nan)   # make the unwritten sample visible
try:
    y = rp.render(spec, sung=True)
finally:
    np.empty = _empty
print("NaN samples in the rendered preview:", int(np.isnan(y).sum()), "of", len(y))

# real drafts: count samples per breath that no note writes
gaps = 0
for d in sorted(glob.glob(str(Path(__file__).resolve().parents[4] / "data/song_spec/drafts/*/*.abc"))):
    try:
        s = load_draft(d)
    except Exception:
        continue
    notes = sorted(s.notes, key=lambda n: n.onset)
    groups, cur = [], []
    for n in notes:
        if cur and (n.line != cur[-1].line or n.onset > cur[-1].onset + cur[-1].dur + 1e-6):
            groups.append(cur); cur = []
        cur.append(n)
    if cur:
        groups.append(cur)
    for g in groups:
        s0 = int(s.seconds(g[0].onset) * SR); s1 = int(s.seconds(g[-1].onset + g[-1].dur) * SR)
        cov = np.zeros(s1 - s0, bool)
        for n in g:
            a, b = int(s.seconds(n.onset) * SR) - s0, int(s.seconds(n.onset + n.dur) * SR) - s0
            cov[a:b] = True
        if (~cov).sum():
            gaps += 1
            print("gap:", Path(d).name, "breath at", g[0].onset, "unwritten samples", int((~cov).sum()))
print("breaths with unwritten samples in real drafts:", gaps)
