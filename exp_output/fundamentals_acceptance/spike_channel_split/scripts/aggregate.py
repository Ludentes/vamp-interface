"""spike_channel_split table. Run from repo root: python3 aggregate.py > results/table.md"""
import json, statistics as st
F = "exp_output/fundamentals_acceptance"; T = F + "/spike_channel_split"; S = range(1, 9)
m = lambda x: round(st.median(x), 3)
sw = json.load(open(f"{T}/results/swing.json")); vs = json.load(open(f"{T}/results/swing_vocal.json"))
def arm(name, H, A, swk, vsk):
    D = [json.load(open(f"{H}")) if False else json.load(open(h))["dims"] for h in H]
    rows = {"recall": [d["intelligibility"]["word_recall"] for d in D],
      "whisper": [d["intelligibility"]["asr"]["whisper"]["word_recall"] for d in D],
      "skipped": [d["completeness"]["skipped_lines"] for d in D], "kappa": [d["melody"]["dtw_kappa"] for d in D],
      "aas": [json.load(open(a))["line_coverage_mean"] for a in A]}
    if swk: rows["mix_swing"] = [sw[k]["ratio"] for k in swk]
    if vsk: rows["vocal_swing"] = [vs[k]["ratio"] for k in vsk]
    print(f"### {name}\n| | " + " | ".join(f"s{s}" for s in S) + " | median | range |\n|---|" + "---|" * 10)
    for k, v in rows.items(): print(f"| {k} | " + " | ".join(str(round(x, 3)) for x in v) + f" | {m(v)} | {round(min(v),3)}-{round(max(v),3)} |")
    print()
for a, nm in (("s1", "S1: codes voice-only, start latent D2"), ("s2", "S2: codes D2, start latent voice-only")):
    arm(nm, [f"{T}/results/harness/{a}_k3_s{s}.json" for s in S], [f"{T}/aas/{a}_k3_s{s}.json" for s in S],
        [f"{a}_k3_s{s}" for s in S], [f"{a}_k3_s{s}" for s in S])
# references (stored): A1 voice-only, D2
arm("ref A1 voice-only both routes", [f"{F}/spike_jazz_words/results/harness/a1_k3_s{s}.json" for s in S], [f"{F}/spike_jazz_words/aas/a1_k3_s{s}.json" for s in S], None, None)
arm("ref D2 both routes", [f"{F}/spike_carve_bass/results/harness/d2_k3_s{s}.json" for s in S], [f"{F}/spike_carve_bass/aas/d2_k3_s{s}.json" for s in S],
    None, None)
c = json.load(open(f"{T}/results/harness/ctl_d2_k3_s2.json"))["dims"]; o = json.load(open(f"{F}/spike_carve_bass/results/harness/d2_k3_s2.json"))["dims"]
print("control d2 s2: new", c["intelligibility"]["word_recall"], "stored", o["intelligibility"]["word_recall"], "skipped", c["completeness"]["skipped_lines"], o["completeness"]["skipped_lines"])
