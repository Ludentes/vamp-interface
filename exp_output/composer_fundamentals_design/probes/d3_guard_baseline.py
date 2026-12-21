"""Design probe d3: today's verdicts on the guard set (Umka v3 drafts, electro-swing acceptance drafts and staged
artifacts), so the design can state what "must still check" means. Read-only.
Run: .venv-music/bin/python -I exp_output/composer_fundamentals_design/probes/d3_guard_baseline.py"""
import json, pathlib, sys, glob
REPO = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from scripts.music_spec import score_spec, staged, style_regression as R
from scripts.music_spec.spec import load_draft
out = {"drafts": {}, "staged": {}}
paths = sorted(glob.glob(str(REPO / "data/song_spec/drafts/umka_v3/*.abc"))) + \
    sorted(glob.glob(str(REPO / "exp_output/electro_swing/acceptance/drafts/*.abc")))
for p in paths:
    try:
        spec = load_draft(p)
        g = score_spec.gates(spec)
        out["drafts"][str(pathlib.Path(p).relative_to(REPO))] = {"style": spec.style, "failed_gates": {k: v for k, v in g.items() if v}}
    except Exception as e:
        out["drafts"][str(pathlib.Path(p).relative_to(REPO))] = f"ERROR {type(e).__name__}: {e}"
for art in sorted(glob.glob(str(REPO / "exp_output/electro_swing/acceptance/staged/*/artifacts.json"))) + \
        sorted(glob.glob(str(REPO / "exp_output/final_v3/staged/v3*_c*/artifacts.json"))):
    res = R.validate_set(pathlib.Path(art))
    out["staged"][str(pathlib.Path(art).relative_to(REPO))] = {k: (len(v) if isinstance(v, list) else v) for k, v in res.items()}
for k, v in out["drafts"].items(): print("DRAFT", k, v)
for k, v in out["staged"].items(): print("STAGED", k, v)
pathlib.Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
