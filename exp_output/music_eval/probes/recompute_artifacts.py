"""Recompute only dims.artifacts (and the gates) in existing result JSONs, after the review-v14 fix to the click
detector's block edges. Avoids re-running separation/ASR. Also rewrites the per-song summary .md.

    CUDA_VISIBLE_DEVICES="" bash scripts/music_eval/uvrun.sh python exp_output/music_eval/probes/recompute_artifacts.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from scripts.music_eval import spectral as SP  # noqa: E402
from scripts.music_eval.evaluate import summary_md  # noqa: E402
from scripts.music_eval.gates import check  # noqa: E402

for p in sorted((ROOT / "exp_output/music_eval/results").glob("*/*.json")):
    if p.parent.name == "review":
        continue
    r = json.loads(p.read_text())
    if "dims" not in r or "file" not in r:
        continue
    old = r["dims"].get("artifacts", {}).get("clicks")
    r["dims"]["artifacts"] = SP.artifacts(r["file"])
    r["gates"] = check(r)
    p.write_text(json.dumps(r, indent=1, ensure_ascii=False))
    md = p.with_suffix(".md")
    if md.exists():
        md.write_text(summary_md(r, r.get("label", "")))
    print(p.parent.name, p.stem, old, "->", r["dims"]["artifacts"]["clicks"], flush=True)
