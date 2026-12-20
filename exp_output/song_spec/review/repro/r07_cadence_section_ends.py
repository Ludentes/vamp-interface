# Shows: cadence scores a 1-2 note pickup ("intro" section) as a section end, and an empty section (0 notes) re-scores the previous section's end.
import sys; sys.path.insert(0, ".")
from scripts.music_spec.spec import load_draft
from scripts.music_spec.score_spec import harmony_scores
def ends(s):
    out = []
    bounds = [t for t, _ in s.sections[1:]] + [s.bars[-1][0] + s.bars[-1][1]]
    for i, ((t0, lab), end) in enumerate(zip(s.sections, bounds)):
        last = [n for n in s.notes if n.onset < end]
        if not last: continue
        f = s.chord_at(last[-1].onset + last[-1].dur - 1e-6)
        before = [c for c in s.chords if c.time < f.time]
        tonic = f.root == s.tonic and (f.quality.startswith("m") and "maj" not in f.quality) == s.minor
        dom = f.root == (s.tonic + 7) % 12
        appr = bool(before) and before[-1].root in ((s.tonic + 7) % 12, (s.tonic + 5) % 12)
        v = 0.7 * tonic + 0.3 * (appr and tonic) + (0.5 * dom if dom and i != len(bounds) - 1 else 0)
        out.append((lab, f"last note q{last[-1].onset:g}", f.symbol, round(v, 2), f"notes in section {sum(t0 <= n.onset < end for n in s.notes)}"))
    return out
for p in ["data/song_spec/drafts/yue2/en_s5.abc", "data/song_spec/drafts/yue2/en_s6.abc", "data/song_spec/drafts/yue2/ru_s1.abc"]:
    s = load_draft(p)
    print(p, s.key, "cadence", round(harmony_scores(s)["cadence"], 3))
    for e in ends(s): print("   ", e)
