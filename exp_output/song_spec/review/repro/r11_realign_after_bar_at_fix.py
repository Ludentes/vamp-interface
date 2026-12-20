# Shows: with bar_at fixed, re-running the DP aligner changes YuE2 text scores (the stored "best-case" sidecars were optimised against wrong downbeat weights).
import sys, glob, json; sys.path.insert(0, ".")
from scripts.music_spec import spec as S
from scripts.music_spec.align import align
from scripts.music_spec.lyrics import load_lyrics
from scripts.music_spec.score_spec import score, select
def fixed_bar_at(self, t):
    for b in self.bars:
        if b[0] - 1e-9 <= t < b[0] + b[1] - 1e-9:
            return b
    return self.bars[-1]
S.Spec.bar_at = fixed_bar_at
for lang in ("en", "ru"):
    old, new = [], []
    for p in sorted(glob.glob(f"data/song_spec/drafts/yue2/{lang}_s*.abc")):
        sp = S.load_draft(p); r0 = score(sp); old.append(r0)
        side = json.load(open(p[:-4] + ".lyrics.json")); lyr = load_lyrics(side["lyrics"])
        bare = S.from_abc(open(p).read(), sp.name)
        lines = align(bare, lyr)
        r1 = score(S.attach_sidecar(bare, {"lines": lines}, lyr)) if lines else r0
        new.append(r1)
        if r0["pass"] or r1["pass"]:
            print(f"{sp.name:7s} fixed-bar_at text with stored sidecar {r0['means']['text']:.3f} | re-aligned {r1['means']['text']:.3f}  pass {r0['pass']}->{r1['pass']}")
    print(lang, "winner stored sidecars:", select(old)["winner"], " re-aligned:", select(new)["winner"])
