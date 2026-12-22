"""spike_blues_tempo: per-line harness coverage (GigaAM, median over 8 seeds), skipped-seed counts and ACE alignment path frames
(median over 8 seeds) for b0, FAST, T90, T76. Usage: python3 perline_all.py"""
import json, statistics as st
R = "/home/newub/w/vamp-interface/exp_output/fundamentals_acceptance/"; W = R + "spike_blues_words/"; T = R + "spike_blues_tempo/"
arms = {"b0": W, "fast": W, "t90": T, "t76": T}
H = {a: [json.load(open(p + f"results/harness/{a}_s{s}.json"))["dims"]["completeness"]["by_asr"]["gigaam"]["lines"] for s in range(1, 9)] for a, p in arms.items()}
A = {a: [[l for l in json.load(open(p + f"aas/{a}_s{s}.json"))["lines"] if not l["is_tag"]] for s in range(1, 9)] for a, p in arms.items()}
print("| line | text | " + " | ".join(f"cov {a}" for a in arms) + " | skipped seeds (b0/fast/t90/t76) | " + " | ".join(f"path frames {a}" for a in arms) + " |\n|" + "---|" * (3 + 3 * len(arms)))
for i in range(9):
    print(f"| {i+1} | {H['b0'][0][i]['text']} | " + " | ".join(f"{st.median(x[i]['coverage'] for x in H[a]):.2f}" for a in arms) + " | "
          + "/".join(str(sum(x[i]['status'] == 'skipped' for x in H[a])) for a in arms) + " | "
          + " | ".join(f"{st.median(x[i]['path_frames'] for x in A[a]):.0f}" for a in arms) + " |")
def grp(a, idx): return st.median(st.mean(x[i]['coverage'] for i in idx) for x in H[a])
print("\nMedian over seeds of the mean line coverage, lines 1-2 / lines 4-6:")
for a in arms: print(f"- {a}: {grp(a,[0,1]):.2f} / {grp(a,[3,4,5]):.2f}")
