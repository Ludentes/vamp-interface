"""(a) Speaker-embed geometry within and across banks; (b) shared-base test: per-tensor cosine between
two acoustic ONNX files of identical architecture (summary stats only; no weights written out).
Usage: python -I embed_and_weight_probe.py <singers_dir> <chiaki_dir>"""
import sys, pathlib, itertools, numpy as np, onnx
from onnx import numpy_helper
S = pathlib.Path(sys.argv[1]); C = pathlib.Path(sys.argv[2])
banks = {"awata": S/"Awata_Weak_DS_v3/embeds", "oktyabrina": S/"Oktyabrina_DS_v1.1/embeds",
         "daisuke": S/"Daisuke_DS_v114.1 wavenet/embeds", "chiaki": C/"embeds"}
E = {}
for b, d in banks.items():
    for f in sorted(d.glob("*.emb")):
        E[f"{b}/{f.stem}"] = np.fromfile(f, dtype="<f4")
names = list(E); M = np.stack([E[n] for n in names])
print("embeds:", {n: (E[n].shape[0], round(float(np.linalg.norm(E[n])), 2)) for n in names})
cos = (M @ M.T) / np.outer(np.linalg.norm(M, axis=1), np.linalg.norm(M, axis=1))
print("\ncosine matrix (rows/cols in order above):")
for i, n in enumerate(names):
    print(f"  {n:38s}", " ".join(f"{c:+.2f}" for c in cos[i]))
# within-bank pair distances vs cross-bank
def bank(n): return n.split("/")[0]
w = [np.linalg.norm(M[i]-M[j]) for i, j in itertools.combinations(range(len(names)), 2) if bank(names[i]) == bank(names[j])]
x = [np.linalg.norm(M[i]-M[j]) for i, j in itertools.combinations(range(len(names)), 2) if bank(names[i]) != bank(names[j])]
print(f"\nL2 within-bank mean {np.mean(w):.2f} (n={len(w)}), cross-bank mean {np.mean(x):.2f} (n={len(x)})")
# per-dimension stats
print("per-bank mean |x|:", {b: round(float(np.mean([np.abs(E[n]).mean() for n in names if bank(n)==b])),3) for b in banks})
# dspitch/dsdur embeds identical to acoustic ones?
for b, root in [("awata", S/"Awata_Weak_DS_v3"), ("oktyabrina", S/"Oktyabrina_DS_v1.1"), ("daisuke", S/"Daisuke_DS_v114.1 wavenet")]:
    for sub in ("dsdur", "dspitch", "dsvariance"):
        d = root/sub/"embeds"
        if not d.exists(): continue
        for f in sorted(d.glob("*.emb"))[:2]:
            a = np.fromfile(f, dtype="<f4"); key = f"{b}/{f.stem}"
            same = key in E and np.allclose(a, E[key])
            print(f"  {b}/{sub}/{f.stem}: same-as-acoustic-embed={same}")

def load(p):
    m = onnx.load(str(p))
    return {i.name: numpy_helper.to_array(i) for i in m.graph.initializer if not i.name.startswith(("/", "_v_", "onnx::"))}
pairs = [("oktyabrina", S/"Oktyabrina_DS_v1.1/onnx/acoustic.onnx", "daisuke", S/"Daisuke_DS_v114.1 wavenet/onnx/acoustic.onnx"),
         ("awata", S/"Awata_Weak_DS_v3/dsmain/acoustic.onnx", "chiaki", C/"files/acoustic.onnx"),
         ("oktyabrina-var", S/"Oktyabrina_DS_v1.1/dsvariance/onnx/variance.onnx", "daisuke-var", S/"Daisuke_DS_v114.1 wavenet/dsvariance/onnx/variance.onnx"),
         ("oktyabrina-pitch", S/"Oktyabrina_DS_v1.1/dspitch/onnx/pitch.onnx", "daisuke-pitch", S/"Daisuke_DS_v114.1 wavenet/dspitch/onnx/pitch.onnx"),
         ("oktyabrina-dur", S/"Oktyabrina_DS_v1.1/dsdur/onnx/dur.onnx", "daisuke-dur", S/"Daisuke_DS_v114.1 wavenet/dsdur/onnx/dur.onnx"),
         ("oktyabrina-voc", S/"Oktyabrina_DS_v1.1/dsvocoder/pc_tgm_hifigan_100.onnx", "awata-voc", S/"Awata_Weak_DS_v3/dsvocoder/pc_nsf_hifigan_44.1k_hop512_128bin_2025.02.onnx")]
for a, pa, b, pb in pairs:
    A, B = load(pa), load(pb)
    common = [k for k in A if k in B and A[k].shape == B[k].shape and A[k].size > 16]
    cs = {k: float(np.dot(A[k].ravel(), B[k].ravel()) / (np.linalg.norm(A[k]) * np.linalg.norm(B[k]) + 1e-12)) for k in common}
    rel = {k: float(np.linalg.norm(A[k]-B[k]) / (np.linalg.norm(A[k]) + 1e-12)) for k in common}
    print(f"\n{a} vs {b}: named tensors A={len(A)} B={len(B)} same-name-same-shape={len(common)}")
    if cs:
        v = np.array(list(cs.values()))
        print(f"  cosine median {np.median(v):.3f} min {v.min():.3f} max {v.max():.3f}; rel-diff median {np.median(list(rel.values())):.3f}")
        groups = {}
        for k in common:
            g = ".".join(k.split(".")[:2]); groups.setdefault(g, []).append(cs[k])
        print("  by module:", {g: round(float(np.median(v)), 3) for g, v in groups.items()})
        exact = sum(np.array_equal(A[k], B[k]) for k in common)
        print(f"  bit-identical tensors: {exact}/{len(common)}")
