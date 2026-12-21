"""Does the spike driver send A0's workflow apart from the guide/start inputs? Builds workflows with
scripts/run_cover.workflow and diffs them against the stored A0 take workflows (guide_pitch_ru, pexp60fixvib, s1-s4).
Usage: python3 workflow_check.py GUIDE_JSON [START_GUIDE_JSON]"""
import argparse, json, sys
from pathlib import Path
A = Path(__file__).resolve().parents[1]
REPO = A.parents[1]
sys.path.insert(0, str(A / "scripts"))
import run_cover as RC  # noqa: E402
A0 = REPO / "exp_output/guide_pitch_ru/takes"

def flat(d, p=""):
    out = {}
    for k, v in d.items():
        out.update(flat(v, f"{p}{k}.")) if isinstance(v, dict) else out.__setitem__(f"{p}{k}", v)
    return out

guide = sys.argv[1]; start = sys.argv[2] if len(sys.argv) > 2 else None
for seed in range(1, 5):
    a = argparse.Namespace(guide=guide, lyrics="data/song_spec/lyrics/umka.v3b.ru.txt", lang="ru", ace_lang=None,
                           lyric_mode="acute", strength=1.0, caption="capA_dry", timbre_ref=None, source="fsq",
                           noise_start=2, no_aas=False, cell="X", start_guide=start)
    wf, _ = RC.workflow(a, seed, "TAG")
    b = json.loads((A0 / f"v3b_ru_c1f_pexp60fixvib_full_ru_acute_capA_dry_cs1.00_ns2_s{seed}.json").read_text())["workflow"]
    fa, fb = flat(wf), flat(b)
    diff = sorted(k for k in set(fa) | set(fb) if fa.get(k) != fb.get(k))
    print(seed, "diff:", [(k, repr(fa.get(k))[:70], repr(fb.get(k))[:70]) for k in diff])
