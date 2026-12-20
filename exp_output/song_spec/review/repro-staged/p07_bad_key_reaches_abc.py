"""Probe: a key accepted by validate_plan but not an ABC key ('Gx', 'C dorian', 'A minor') is written into the
lead and the ABC header; does from_abc() read it, and as what?"""
from _common import staged, lyric, good
from scripts.music_spec.compose import build
from scripts.music_spec.spec import from_abc

lyr = lyric("lang: en\n[verse]\nThe l+ight is l+ow,\nThe n+ight is l+ong.\n")
L = staged.facts(lyr)
for k in ["Gx", "A minor", "Ebmin", "C dorian"]:
    a = good()
    a["plan"]["key"] = k
    try:
        abc, side = build(staged.assemble(L, a, str(lyr)))
        sp = from_abc(abc)
        print(f"{k!r}: ABC K line {[l for l in abc.splitlines() if l.startswith('K:')]} -> spec key {sp.key!r}")
    except Exception as e:
        print(f"{k!r}: {type(e).__name__}: {e}")
