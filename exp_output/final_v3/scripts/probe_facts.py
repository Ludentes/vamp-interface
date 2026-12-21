"""Probe: what the staged validators see in the v3/v3b lyrics (sections, patterns, similar pairs, feasibility)."""
import sys
from pathlib import Path
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from scripts.music_spec import staged  # noqa: E402

st = staged.COMMON_PRACTICE
for name in sys.argv[1:]:
    L = staged.facts(REPO / f"data/song_spec/lyrics/{name}.txt")
    print(f"== {name}: {len(L)} lines")
    for l in L:
        feas = {b: staged.rhythm_feasible(tuple(l.stressed), "4/4", b, st.syncopation.max_equal_run, st.stress_on_beat,
                                          st.syncopation.max_short_share) for b in (1, 2)}
        print(f"{l.index + 1:2d} {l.section:7s} {len(l.tokens):2d} {l.pattern:10s} end={l.end_punct or '-'} "
              f"fit1={feas[1]} fit2={feas[2]} {' '.join(l.tokens)}")
    pairs = staged.similar_lines(L)
    same = [(i + 1, j + 1) for i, j in pairs if L[i].section == L[j].section]
    print("same-section similar pairs:", len(same))
    print("ends of sections:", sorted(i + 1 for i in staged.ends_of_sections(L)))
