"""Are the existing ace_ru_cover baseline takes (v3b_ru_c1f, K=2 production cell, seeds 1-4) byte-identical in
workflow to what scripts/run_cover.py would send for an arm, apart from the guide audio input (node 10) and the
output prefix / AAS save path? Builds each pitched arm's workflow with run_cover.workflow and diffs it against the
stored baseline workflow. Usage: python3 baseline_workflow_check.py ARM [ARM ...]"""
import json, sys
from pathlib import Path
A = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(A / "scripts"))
import run_cover as RC  # noqa: E402
REPO = A.parents[1]
base_takes = REPO / "exp_output/ace_ru_cover/takes"

def flat(d, p=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, f"{p}{k}."))
        else:
            out[f"{p}{k}"] = v
    return out

for arm in sys.argv[1:]:
    for seed in range(1, 5):
        a = RC.main.__globals__["argparse"].Namespace(
            guide=str(A / f"guides/v3b_ru_c1f_{arm}_full.json"), lyrics="data/song_spec/lyrics/umka.v3b.ru.txt",
            lang="ru", ace_lang=None, lyric_mode="acute", strength=1.0, caption="capA_dry", timbre_ref=None,
            source="fsq", noise_start=2, no_aas=False, cell="X")
        wf, _ = RC.workflow(a, seed, "TAG")
        b = json.loads((base_takes / f"v3b_ru_c1f_full_ru_acute_capA_dry_cs1.00_ns2_s{seed}.json").read_text())["workflow"]
        fa, fb = flat(wf), flat(b)
        diff = sorted(k for k in set(fa) | set(fb) if fa.get(k) != fb.get(k))
        print(arm, seed, "diff keys:", diff)
        for k in diff:
            if k not in ("10.inputs.audio",):
                print("   ", k, repr(fa.get(k))[:120], "|", repr(fb.get(k))[:120])
