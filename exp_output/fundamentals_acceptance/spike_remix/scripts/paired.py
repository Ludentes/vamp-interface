"""spike_remix copy of spike_combine paired.py with R0, R4, R8, M4 added. Output: results/paired.md"""
"""Seed-paired comparison of the jazz arms (K=3, seeds 1-8). Per-seed recall (harness v1.4 word_recall) for every arm;
then for each arm vs a reference, the per-seed differences, their median and mean, a sign count, and an exact
sign-flip permutation p (two-sided, 2^8 flips of the paired differences' signs). Seeds are shared across arms, so
seed effects (seeds 1, 2, 8 weak everywhere) cancel in the differences."""
import glob, itertools, json, re, statistics as st, sys
from pathlib import Path
F = Path(__file__).resolve().parents[2]  # fundamentals_acceptance; globbing finds r*/m4 in spike_remix, others elsewhere
ARMS = {"band (cov_jazz_k3)": "cov_jazz_k3", "A1 voice, old lyrics": "a1_k3", "A3 voice straight": "a3_k3",
        "A2 straight band": "a2_k3", "A4 neutral caption": "a4_k3", "B1 bass+kit": "b1_k3", "B2 kit": "b2_k3",
        "B3 band -12dB": "b3_k3", "C1 carved": "c1_k3", "D1 carved, bass ducked": "d1_k3", "D2 carved, no bass": "d2_k3",
        "S1 codes voice / start D2": "s1_k3", "S2 codes D2 / start voice": "s2_k3", "V1 voice, new lyrics": "v1_k3",
        "M stem mix (V1 vocal + D2 inst)": "m_k3", "E1 switch S=5": "e1_k3", "E2 switch S=6": "e2_k3",
        "R0 D2 remix 0 dB": "r0_k3", "R4 D2 remix +4": "r4_k3", "R8 D2 remix +8": "r8_k3", "M4 V1 vocal +4 over D2 inst": "m4_k3"}
def recall(prefix):
    out = {}
    for f in glob.glob(str(F / "**" / "harness" / f"{prefix}_s*.json"), recursive=True):
        m = re.search(rf"{prefix}_s(\d+)\.json$", f)
        if m:
            out[int(m.group(1))] = json.load(open(f))["dims"]["intelligibility"]["word_recall"]
    return out
R = {k: recall(v) for k, v in ARMS.items()}
R = {k: v for k, v in R.items() if len(v) == 8}
print("| arm | " + " | ".join(f"s{i}" for i in range(1, 9)) + " | median |")
print("|---" * 10 + "|")
for k, v in R.items():
    print(f"| {k} | " + " | ".join(f"{v[i]:.2f}" for i in range(1, 9)) + f" | {st.median(v.values()):.3f} |")
def perm_p(d):
    obs = abs(sum(d)); n = 0
    for signs in itertools.product((1, -1), repeat=len(d)):
        n += abs(sum(s * x for s, x in zip(signs, d))) >= obs - 1e-12
    return n / 2 ** len(d)
refs = [r for r in ("V1 voice, new lyrics", "D2 carved, no bass") if r in R]
for ref in refs:
    print(f"\nPaired against {ref}: per-seed difference arm - ref")
    print("| arm | median diff | mean diff | arm better / worse seeds | sign-flip p |\n|---|---|---|---|---|")
    for k, v in R.items():
        if k == ref: continue
        d = [v[i] - R[ref][i] for i in range(1, 9)]
        print(f"| {k} | {st.median(d):+.3f} | {st.mean(d):+.3f} | {sum(x > 0 for x in d)} / {sum(x < 0 for x in d)} | {perm_p(d):.3f} |")
