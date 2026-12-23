"""The proof that the English song is the Russian song apart from the words. Drafts: notes (pitch, onset, duration), chords,
bars, meter, key, tempo, sections and stresses, and the .abc files (which hold no words) byte for byte. Builds, when their
score.json is given: every sung note and breath, chord, band note and drum hit after the swing, transposition, intro and outro.
Usage (repo root): .venv-music/bin/python -m exp_output.fundamentals_acceptance.jazz_en.test_same_music VERSION [--builds EN_SCORE.json RU_SCORE.json]
It first proves it can fail: a copy with one pitch, onset, duration or chord changed must be caught."""
import copy, json, re, sys
from pathlib import Path
from scripts.music_spec.spec import load_draft, syllable_tokens

HERE = Path(__file__).resolve().parent; RU = HERE.parent / "jazz_rewrite"


def music(sp):
    return {"notes": [[n.pitch, float(n.onset), float(n.dur)] for n in sp.notes],
            "chords": [[float(c.time), c.symbol] for c in sp.chords], "bars": [[float(x) for x in b[:2]] for b in sp.bars],
            "syllable starts": [float(n.onset) for _, n, _ in syllable_tokens(sp)], "bpm": sp.bpm,
            "syllables": [[x.line, x.stressed, x.line_end] for x in sp.lyrics.syllables],
            "sections": [list(x) for x in sp.lyrics.sections]}


def built(p):
    d = json.loads(Path(p).read_text())
    return {"vocal": [[v[k] for k in ("onset_q", "dur_q", "pitch", "line")] + [v["kind"] == "breath"] for v in d["vocal"]],
            **{k: d[k] for k in ("chords", "bpm", "drums", "accompaniment", "line_spans_q", "form", "meter", "texture", "feel")}}


def diff(a, b): return [k for k in a if a[k] != b[k]]
def lead(p): return p.with_suffix(".lead").read_text(encoding="utf-8").splitlines()
def head(p): return [l for l in lead(p) if re.match(r"meter|key|bpm|style|chords|%", l)]
def tune(p): return [re.sub(r"[^\s:~]+:(?=[A-G])", "", l) for l in lead(p) if re.search(r":[A-G][b#]?\d:", l)]


ver = sys.argv[1]; fail = False
if "--builds" in sys.argv:
    x, y = sys.argv[sys.argv.index("--builds") + 1:][:2]; A, B = built(x), built(y); d = diff(A, B)
    m = copy.deepcopy(A); m["vocal"][5][0] += .01; assert "vocal" in diff(m, B), "a moved sung note was not caught"
    print(f"built {x} = {y}: {'SAME' if not d else 'DIFFERENT ' + str(d)}; {len(A['vocal'])} vocal notes, {len(A['accompaniment'])} band notes, {len(A['drums'])} hits")
    sys.exit(int(bool(d)))
for tail in ("", "_square"):
    en, ru = HERE / f"jazz_en_{ver}{tail}.abc", RU / f"jazz_ru_v6{tail}.abc"
    A, B = music(load_draft(str(en))), music(load_draft(str(ru)))
    for key, i, j in (("notes", 5, 0), ("notes", 5, 1), ("notes", 5, 2), ("chords", 3, 1)):   # the test can fail
        m = copy.deepcopy(A); m[key][i][j] = "X" if key == "chords" else m[key][i][j] + .5
        assert key in diff(m, B), f"a changed {key} was not caught"
    d = diff(A, B); same = en.read_bytes() == ru.read_bytes(); t = tune(en) == tune(ru) and len(tune(en)) == 8
    ok = not d and same and t and head(en) == head(ru)
    print(f"{en.name} = {ru.name}: {'SAME' if ok else 'DIFFERENT ' + str(d)}; {len(A['notes'])} notes, {len(A['chords'])} chords, {len(A['bars'])} bars, {A['bpm']} bpm; abc bytes equal {same}, lead tune equal {t}, lead header equal {head(en) == head(ru)}")
    fail |= not ok
sys.exit(int(fail))
