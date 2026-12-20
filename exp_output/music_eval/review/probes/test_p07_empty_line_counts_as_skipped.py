"""PROBE (FAILS = bug): a lyric line that normalises to no words (e.g. a dash, '...' or '(*)' line kept by
lyric_lines) gets coverage 0/1 = 0 -> status 'skipped', so the no_skipped_line gate fails on every render."""
from scripts.music_eval import completeness as C
from scripts.music_eval.textnorm import lyric_lines, normalise


def test_wordless_line_is_not_skipped(tmp_path):
    p = tmp_path / "l.txt"
    p.write_text("hello there my friend\n—\nsee you again soon\n", encoding="utf-8")
    lines = [normalise(x) for x in lyric_lines(p)]
    hyp = [w for ln in lines for w in ln]
    r = C.analyse(lines, hyp)
    assert r["skipped_lines"] == 0, [x for x in r["lines"] if x["status"] != "ok"]
