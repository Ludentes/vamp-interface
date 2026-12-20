# Shows: harmonic_rhythm counts chord changes in bars with no vocal notes (YuE2 intros/outros) but divides by sung bars only, and
# counts the first chord as a "change"; cadence treats a pickup into the verse as the end of an "intro" section.
import sys, glob; sys.path.insert(0, ".")
from scripts.music_spec.spec import load_draft
from scripts.music_spec.score_spec import harmony_scores, band
def hr_variants(s):
    sung = [b for b in s.bars if any(b[0] <= n.onset < b[0] + b[1] for n in s.notes)]
    insung = lambda t: any(b[0] <= t < b[0] + b[1] for b in sung)
    syms = [c.symbol for c in s.chords]
    ch_all = sum(1 for i, x in enumerate(syms) if i == 0 or x != syms[i - 1])
    ch_sung = sum(1 for i, c in enumerate(s.chords) if insung(c.time) and (i == 0 or c.symbol != s.chords[i - 1].symbol))
    return len(sung), ch_all, ch_sung, ch_all / len(sung), ch_sung / len(sung)
for p in sorted(glob.glob("data/song_spec/drafts/*/*.abc")):
    s = load_draft(p)
    if not s.notes: continue
    nb, a, b, ra, rb = hr_variants(s)
    ends = []
    bounds = [t for t, _ in s.sections[1:]] + [s.bars[-1][0] + s.bars[-1][1]]
    for (t0, lab), end in zip(s.sections, bounds):
        last = [n for n in s.notes if n.onset < end]
        if last: ends.append((lab, round(end - last[-1].onset - last[-1].dur, 2), len([n for n in s.notes if t0 <= n.onset < end])))
    print(f"{p.split('drafts/')[1]:18s} sung bars {nb:2d} bars {len(s.bars):2d} changes all/sung {a}/{b} rate {ra:.2f}/{rb:.2f}"
          f" hr {harmony_scores(s)['harmonic_rhythm']:.2f}  cadence ends (label, gap after last note, notes in section): {ends}")
