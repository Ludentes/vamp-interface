"""Per-line harness coverage (GigaAM, harness alignment) median over 8 seeds for each shard arm. Usage: python3 perline_arms.py"""
import json, statistics as st
S = "/home/newub/w/vamp-interface/exp_output/fundamentals_acceptance/spike_blues_words/results/harness/"
arms = ["b0", "fast", "cap"]; D = {a: [json.load(open(S + f"{a}_s{s}.json"))["dims"]["completeness"]["by_asr"]["gigaam"]["lines"] for s in range(1, 9)] for a in arms}
print("| line | text | " + " | ".join(arms) + " | skipped-count b0/fast/cap (of 8 seeds) |\n|---|---|---|---|---|---|")
for i in range(9):
    txt = D["b0"][0][i]["text"]
    print(f"| {i+1} | {txt} | " + " | ".join(f"{st.median(x[i]['coverage'] for x in D[a]):.2f}" for a in arms) + " | " + "/".join(str(sum(x[i]['status'] == 'skipped' for x in D[a])) for a in arms) + " |")
