"""Does ACE go quiet in the bridge (lines 16-19) or sing something unintelligible? Per take: separated-vocal RMS (dB)
in the bridge window vs verse 2 (same length), and the GigaAM words the harness heard inside the bridge window.
Bridge window = guide timing of lines 16-19 (Awata K2 s4 GigaAM alignment: 106.6-132.1 s); verse 2 = 54.3-80.0 s.
Separated vocals from the harness cache (as pitch_motion.py). Run: bash scripts/music_eval/uvrun.sh python THIS
-> prints a table (save to ../results/bridge_energy.md)"""
import hashlib, json, sys
from pathlib import Path
import numpy as np
REPO = Path("/home/newub/w/vamp-interface")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import arms as A  # noqa: E402
BR, V2, SR = (106.6, 132.1), (54.3, 80.0), 44100


def vocal(p):
    key = hashlib.sha256(Path(p).read_bytes()).hexdigest()
    for c in (REPO / "exp_output/music_eval/cache/sep").glob(f"{key}*.npz"):
        z = np.load(c); k = [x for x in z.files if "voc" in x.lower()][0]
        v = z[k].astype(np.float32)
        return v.mean(axis=0) if v.ndim == 2 and v.shape[0] <= 2 else (v.mean(axis=1) if v.ndim == 2 else v)
    return None


def db(y, w):
    s = y[int(w[0] * SR):int(w[1] * SR)]
    return 10 * np.log10(np.mean(s ** 2) + 1e-12)


paths = {"AW guide": A.AW_GUIDE, "OKB guide": A.ARMS["OKB_K3"][2], "OKA guide": A.ARMS["OKA_K3"][2]}
print("| take | vocal dB bridge - verse 2 | GigaAM coverage lines 16-19 |\n|---|---|---|")
for lab, p in paths.items():
    y = vocal(p)
    print(f"| {lab} | {db(y, BR) - db(y, V2):+.1f} | (guide) |" if y is not None else f"| {lab} | no cache | |")
for arm in A.ARMS:
    for s, lab, p, hj in A.takes(arm):
        y = vocal(p)
        L = json.loads(hj.read_text())["dims"]["completeness"]["by_asr"]["gigaam"]["lines"]
        cov = [l["coverage"] for l in L if 16 <= l["line"] <= 19]
        d = f"{db(y, BR) - db(y, V2):+.1f}" if y is not None else "no cache"
        print(f"| {lab} | {d} | {cov} |")
