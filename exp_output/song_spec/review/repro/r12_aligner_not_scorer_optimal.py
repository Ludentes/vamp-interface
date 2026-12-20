# Shows: the DP aligner maximises a proxy, not the scorer's text mean; a one-step local search over syllable-run lengths finds
# alignments (still passing all gates) with a higher text mean than the stored "best-case" YuE2 sidecars, under the current code.
import sys, glob, json; sys.path.insert(0, ".")
from scripts.music_spec import spec as S
from scripts.music_spec.lyrics import load_lyrics
from scripts.music_spec.score_spec import score
def lines_from_runs(lyr, runs):
    L = {}
    for s, k in zip(lyr.syllables, runs):
        L.setdefault(s.line, []).extend([s.text] + ["_"] * (k - 1))
    return [" ".join(L[i]) for i in sorted(L)]
def runs_from_lines(lines):
    runs = []
    for l in lines:
        for t in l.split():
            if t == "_": runs[-1] += 1
            else: runs.append(1)
    return runs
def ev(p, lyr, runs):
    bare = S.from_abc(open(p).read(), "x")
    r = score(S.attach_sidecar(bare, {"lines": lines_from_runs(lyr, runs)}, lyr))
    return (r["means"]["text"] if r["pass"] else -1), r
for p in sorted(glob.glob("data/song_spec/drafts/yue2/*_s*.abc")):
    side = json.load(open(p[:-4] + ".lyrics.json"))
    if not side.get("lines"): continue
    lyr = load_lyrics(side["lyrics"]); runs = runs_from_lines(side["lines"])
    base, r0 = ev(p, lyr, runs)
    if base < 0: continue
    best, bestruns = base, runs
    for i in range(len(runs) - 1):          # move one note between neighbouring syllables
        for d in (1, -1):
            r = list(runs); r[i] += d; r[i + 1] -= d
            if min(r) < 1: continue
            v, _ = ev(p, lyr, r)
            if v > best + 1e-9: best, bestruns = v, r
    if best > base + 1e-9:
        print(f"{p.split('/')[-1]:10s} stored DP text {base:.4f} -> one-move neighbour {best:.4f} (passes gates)")
print("done")
