"""Does stage_score at the current HEAD reproduce the committed v3 build log (exp_output/final_v3/builds/<b>/logs/
score.json) once the keys added since are removed? Run before and after Task 40 (CPU, writes only to a temp dir)."""
import json, sys, tempfile
from pathlib import Path
from types import SimpleNamespace
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
import os
os.chdir(REPO)
from scripts.music_symbolic import build
ADDED = ("meter", "roundtrip_readings", "feel", "style", "texture", "drums")
for b, draft, semis in (("v3_en_c1", "data/song_spec/drafts/umka_v3/v3_en_c1.abc", -10),
                        ("v3_ru_s1", "data/song_spec/drafts/umka_v3/v3_ru_s1.abc", -10)):
    out = Path(tempfile.mkdtemp())
    a = SimpleNamespace(no_breaths=False, transpose=semis, tessitura=None, accomp_rule="auto", from_stage="score",
                        tempo="flat", seed=0)
    ctx = build.Ctx(Path(draft), out, a)
    build.stage_score(ctx)
    new = json.loads((out / "logs/score.json").read_text())
    old = json.loads((REPO / f"exp_output/final_v3/builds/{b}/logs/score.json").read_text())
    for k in ADDED:
        new.pop(k, None)
    new["musicxml"] = Path(new["musicxml"]).name
    old["musicxml"] = Path(old["musicxml"]).name
    diff = [k for k in set(new) | set(old) if new.get(k) != old.get(k)]
    print(b, "equal" if not diff else f"differs in {diff}", sorted(set(new) ^ set(old)))
