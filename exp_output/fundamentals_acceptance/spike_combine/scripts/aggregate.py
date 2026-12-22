"""spike_combine table. Run from repo root: python3 aggregate.py > results/table.md"""
import json, statistics as st
F = "exp_output/fundamentals_acceptance"; T = F + "/spike_combine"; S = range(1, 9)
m = lambda x: round(st.median(x), 3)
sw = json.load(open(f"{T}/results/swing.json")); vs = json.load(open(f"{T}/results/swing_vocal.json"))
swv1 = json.load(open(f"{F}/spike_voice_newlyrics/results/swing.json")); swd2 = json.load(open(f"{F}/spike_carve_bass/results/swing.json"))
vsd2 = json.load(open(f"{F}/spike_carve_bass/results/swing_vocal_d2.json"))
def arm(name, H, A, swv, vsv):
    D = [json.load(open(h))["dims"] for h in H]
    rows = {"recall": [d["intelligibility"]["word_recall"] for d in D],
      "whisper": [d["intelligibility"]["asr"]["whisper"]["word_recall"] for d in D],
      "skipped": [d["completeness"]["skipped_lines"] for d in D], "kappa": [d["melody"]["dtw_kappa"] for d in D]}
    if A: rows["aas"] = [json.load(open(a))["line_coverage_mean"] for a in A]
    if swv: rows["mix_swing"] = swv
    if vsv: rows["vocal_swing"] = vsv
    print(f"### {name}\n| | " + " | ".join(f"s{s}" for s in S) + " | median | range |\n|---|" + "---|" * 10)
    for k, v in rows.items(): print(f"| {k} | " + " | ".join(str(round(x, 3)) for x in v) + f" | {m(v)} | {round(min(v),3)}-{round(max(v),3)} |")
    print()
H = lambda base, p: [f"{base}/results/harness/{p}_s{s}.json" for s in S]
for a, nm in (("e1_k3", "E1: voice steps 3-4, band steps 5-7 (S=5)"), ("e2_k3", "E2: voice steps 3-5, band steps 6-7 (S=6)")):
    arm(nm, H(T, a), [f"{T}/aas/{a}_s{s}.json" for s in S], [sw[f"{a}_s{s}"]["ratio"] for s in S], [vs[f"{a}_s{s}"]["ratio"] for s in S])
arm("M: V1 vocal stem + D2 instrumental stem (aas n/a: not an ACE take)", H(T, "m_k3"), None, [sw[f"m_k3_s{s}"]["ratio"] for s in S], [vs[f"v1_s{s}"]["ratio"] for s in S])
arm("ref V1 voice-only (stored)", H(f"{F}/spike_voice_newlyrics", "v1_k3"), [f"{F}/spike_voice_newlyrics/aas/v1_k3_s{s}.json" for s in S],
    [swv1[f"v1_k3_s{s}"]["ratio"] for s in S], [vs[f"v1_s{s}"]["ratio"] for s in S])
arm("ref D2 carved band, no bass (stored)", H(f"{F}/spike_carve_bass", "d2_k3"), [f"{F}/spike_carve_bass/aas/d2_k3_s{s}.json" for s in S],
    [swd2[f"d2_k3_s{s}"]["ratio"] for s in S], [vsd2[f"d2_s{s}"]["ratio"] for s in S])
c = json.load(open(f"{T}/results/harness/ctl_v_k3_s2.json"))["dims"]; o = json.load(open(f"{F}/spike_voice_newlyrics/results/harness/v1_k3_s2.json"))["dims"]
print("control (chain, voice model both halves, S=5) s2: recall", c["intelligibility"]["word_recall"], "stored V1", o["intelligibility"]["word_recall"],
      "skipped", c["completeness"]["skipped_lines"], o["completeness"]["skipped_lines"])
