"""Probe 5: sidecar "chords" override. Builds en_A with extended chords via compose.build, then
(a) checks the round trip (full symbols back, aligned with ABC times);
(b) shifts one sidecar chord time / swaps a symbol / drops one, writes ABC+sidecar to a temp dir, runs load_draft + score_spec.score
    and reports whether anything flags the mismatch (expected: SidecarError surfaced as a gate failure).
(c) also feeds the non-native chord through a space-separated alteration in the lead.
Run: uv run --no-project --with pronouncing python exp_output/song_spec/review/repro-chords/p5_sidecar_align.py"""
import copy, json, sys, tempfile
from pathlib import Path
REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
from scripts.music_spec.compose import build
from scripts.music_spec.spec import load_draft, from_abc, attach_sidecar, SidecarError
from scripts.music_spec.lyrics import load_lyrics
from scripts.music_spec.score_spec import score

lead = (REPO / "data/song_spec/drafts/claude/en_A.lead").read_text(encoding="utf-8")
lead = lead.replace("chords: Eb Cm | Bb7 Eb | Eb Ab | Fm Bb7", "chords: Ebmaj9 Cm9 | Bb13 Eb6/9 | Ebadd9 Abmaj7#11 | Fm11 Bb7b9", 1)
abc, side = build(lead)
lyr = load_lyrics(REPO / side["lyrics"])
spec = attach_sidecar(from_abc(abc), copy.deepcopy(side), lyr)
print("(a) round trip:", [c.symbol for c in spec.chords[:8]])
print("    ABC chords:", [s for s in __import__("re").findall(r'"([^"]+)"', abc)][:8])

def run(label, side2):
    d = Path(tempfile.mkdtemp(prefix="p5_", dir=REPO / "exp_output/song_spec/review/repro-chords"))
    (d / "x.abc").write_text(abc, encoding="utf-8")
    (d / "x.lyrics.json").write_text(json.dumps(side2), encoding="utf-8")
    try:
        attach_sidecar(from_abc(abc), copy.deepcopy(side2), lyr)
        direct = "attach_sidecar accepted"
    except SidecarError as e:
        direct = f"attach_sidecar raised SidecarError({e})"
    s = load_draft(d / "x.abc")
    r = score(s)
    print(f"(b) {label}: {direct}; load_draft chords[0:3]={[c.symbol for c in s.chords[:3]]}; "
          f"gates={ {k: v for k, v in r['gates'].items() if v} }; pass={r['pass']}")
    for f in d.iterdir():
        f.unlink()
    d.rmdir()

s2 = copy.deepcopy(side); s2["chords"][1][0] += 0.5
run("sidecar time shifted", s2)
s3 = copy.deepcopy(side); s3["chords"][1][1] = "Ebmaj9"   # Cm9 replaced by a chord whose native form differs
run("sidecar symbol changed", s3)
s4 = copy.deepcopy(side); s4["chords"].pop()
run("sidecar chord dropped", s4)
run("sidecar intact", side)
