# Shows: pool means and winners with (1) bar_at fixed and (2) harmonic_rhythm counting only chords in sung bars, vs current code.
import sys, glob, statistics; sys.path.insert(0, ".")
from scripts.music_spec import spec as S, score_spec as SS
orig_bar_at, orig_h = S.Spec.bar_at, SS.harmony_scores
def fixed_bar_at(self, t):
    for b in self.bars:
        if b[0] - 1e-9 <= t < b[0] + b[1] - 1e-9:
            return b
    return self.bars[-1]
def fixed_h(spec):
    out = orig_h(spec)
    sung = [b for b in spec.bars if any(b[0] <= n.onset < b[0] + b[1] for n in spec.notes)]
    ins = [c for c in spec.chords if any(b[0] <= c.time < b[0] + b[1] for b in sung)]
    ch = sum(1 for i, c in enumerate(ins) if i > 0 and c.symbol != ins[i - 1].symbol)
    out["harmonic_rhythm"] = SS.band(ch / max(1, len(sung)), 0.5, 2.0, 1.0)
    return out
pools = {k: f"data/song_spec/drafts/{v}" for k, v in
         {"claude_en": "claude/en_*.abc", "claude_ru": "claude/ru_*.abc", "yue2_en": "yue2/en_s*.abc", "yue2_ru": "yue2/ru_s*.abc"}.items()}
for label, patch in (("current", False), ("fixed", True)):
    S.Spec.bar_at = fixed_bar_at if patch else orig_bar_at
    SS.harmony_scores = fixed_h if patch else orig_h
    for k, pat in pools.items():
        rs = [SS.score(S.load_draft(p)) for p in sorted(glob.glob(pat))]
        ok = [r for r in rs if r["pass"]]
        m = {g: round(statistics.mean(r["means"][g] for r in ok), 3) for g in ("text", "melody", "rhythm", "harmony")}
        print(f"{label:7s} {k:9s} pass {len(ok)}/{len(rs)} means {m} winner {SS.select(rs)['winner']}")
