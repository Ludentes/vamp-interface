"""Do our scores recognise a great tune? Scores the famous tunes, our own songs, and disturbed copies. Run from the repo root with .venv-music."""
import json, sys, statistics as st
from pathlib import Path
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R.parents[2]))
from scripts.music_spec import corrupt, phrase_check as P
from scripts.music_spec.score_spec import score
from scripts.music_spec.spec import load_draft
E = R.parent; cal = P.load_calibration()
S = {n: R / f"drafts/{n}.abc" for n in ("korob", "ode", "auld")} | {"quick": E / "2026-12-25-genre-scan/drafts/scan.abc",
     "jazz": E / "2026-12-23-jazz/drafts/jazz_ru_v6_hard.abc", "blues": E / "2026-12-23-blues/drafts/blues_ru_v4.abc"}
out = {}
def row(name, sp):
    r = score(sp); f = P.check(P.from_spec(sp, name), cal); out[name] = {"score": r, "phrase": f}
    sf = f["song_features"]
    return dict(**r["means"], stable=sf["share_final_stable"], steps=sf["share_steps"], repeat=sf["repetition"]), r, f
for n, p in S.items():
    sp = load_draft(str(p)); m, r, f = row(n, sp)
    print(f"{n:8s}", {k: round(v, 2) for k, v in m.items()}, "FAIL", {k: v for k, v in r["gates"].items() if v}, "|", f["findings"])
    print("   melody parts", r["scores"]["melody"])
    d = [row(f"{n}_notes{s}", corrupt.perturb_pitches(sp, seed=s))[0] for s in range(10)]
    print("   notes disturbed x10: melody", round(st.mean(x["melody"] for x in d), 2), "harmony", round(st.mean(x["harmony"] for x in d), 2),
          "| chords shifted: harmony", round(row(f"{n}_chords", corrupt.rotate_chords(sp))[0]["harmony"], 2))
(R / "results/notation.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str))
