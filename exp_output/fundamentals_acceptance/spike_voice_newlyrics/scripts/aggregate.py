"""A1 vs V1 per seed. Run from repo root."""
import json, statistics as st
F="exp_output/fundamentals_acceptance"; A=f"{F}/spike_jazz_words"; V=f"{F}/spike_voice_newlyrics"; S=range(1,9)
m=lambda x: round(st.median(x),3)
def get(base,pre,aasd):
    D=[json.load(open(f"{base}/results/harness/{pre}_k3_s{s}.json"))["dims"] for s in S]
    return {"recall":[d["intelligibility"]["word_recall"] for d in D],
     "whisper":[d["intelligibility"]["asr"]["whisper"]["word_recall"] for d in D],
     "skipped":[d["completeness"]["skipped_lines"] for d in D],
     "kappa":[d["melody"]["dtw_kappa"] for d in D],
     "aas":[json.load(open(f"{aasd}/aas/{pre}_k3_s{s}.json"))["line_coverage_mean"] for s in S]}
a=get(A,"a1",A); v=get(V,"v1",V)
sw=json.load(open(f"{V}/results/swing.json"))
v["swing"]=[sw[f"v1_k3_s{s}"]["ratio"] for s in S]
for n,r in (("A1",a),("V1",v)):
    print(f"### {n}\n| | "+" | ".join(f"s{s}" for s in S)+" | median |\n|---|"+"---|"*9)
    for k,x in r.items(): print(f"| {k} | "+" | ".join(str(round(y,3)) for y in x)+f" | {m(x)} |")
    print()
d=[y-x for x,y in zip(a["recall"],v["recall"])]
print("recall V1-A1 per seed", [round(x,3) for x in d], "median diff", m(d), "median-of-medians diff", round(m(v["recall"])-m(a["recall"]),3))
