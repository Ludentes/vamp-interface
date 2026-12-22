"""Aggregate arms: per-arm medians/ranges from harness JSONs, aas coverage, swing. Run from repo root."""
import json, statistics as st, glob, os
SP = "exp_output/fundamentals_acceptance/spike_jazz_words"; F = "exp_output/fundamentals_acceptance"
sw = json.load(open(f"{SP}/results/swing.json"))
sw.update(json.load(open(f"{F}/jazz/cover/results/swing_takes.json")))
def med(x): return round(st.median(x), 3)
def row(name, files, aas_files, tags, guide=None):
    D = [json.load(open(f))["dims"] for f in files]
    g = [d["intelligibility"]["asr"]["gigaam"]["word_recall"] for d in D]
    w = [d["intelligibility"]["asr"]["whisper"]["word_recall"] for d in D]
    r = [d["intelligibility"]["word_recall"] for d in D]
    sk = [d["completeness"]["skipped_lines"] for d in D]
    kp = [d["melody"]["dtw_kappa"] for d in D]
    ac = [json.load(open(a))["line_coverage_mean"] for a in aas_files]
    sws = [sw[t]["ratio"] if isinstance(sw.get(t), dict) else sw[t] for t in tags if t in sw]
    gr = ""
    if guide:
        gd = json.load(open(guide))["dims"]; gr = f'{gd["intelligibility"]["word_recall"]} / skipped {gd["completeness"]["skipped_lines"]}'
    rng = f"{min(r):.2f}-{max(r):.2f}"
    return f"| {name} | {gr} | {med(r)} ({rng}) | {med(g)} / {med(w)} | {med(sk)} | {med(kp)} | {med(ac)} | {med(sws) if sws else ''} | n={len(D)} |"
print("| arm | guide recall (primary) / skipped | cover recall median (range) | GigaAM / Whisper median | skipped lines median | kappa median | ACE aas coverage median | cover swing median | n |\n|---|---|---|---|---|---|---|---|---|")
base = [f"{F}/jazz/cover/results/harness/cov_jazz_k3_s{s}.json" for s in range(1, 9)]
print(row("baseline (stored)", base, [f"{F}/jazz/cover/aas/cov_jazz_k3_s{s}.json" for s in range(1, 9)], [f"cov_jazz_k3_s{s}" for s in range(1, 9)], f"{F}/diagnosis_recall/guide_jazz.json"))
for a, gf in (("a1", "guide_a1"), ("a2", "guide_a2"), ("a3", "guide_a3"), ("a4", None)):
    tags = [f"{a}_k3_s{s}" for s in range(1, 9)]
    print(row({"a1": "A1 vocal-only guide", "a2": "A2 straight guide", "a3": "A3 vocal-only straight", "a4": "A4 neutral caption"}[a],
              [f"{SP}/results/harness/{t}.json" for t in tags], [f"{SP}/aas/{t}.json" for t in tags], tags,
              f"{SP}/results/{gf}.json" if gf else f"{F}/diagnosis_recall/guide_jazz.json"))
print(); print("per-seed primary recall:")
for a in ("a1", "a2", "a3", "a4"):
    print(a, [json.load(open(f"{SP}/results/harness/{a}_k3_s{s}.json"))["dims"]["intelligibility"]["word_recall"] for s in range(1, 9)])
print("base", [json.load(open(f))["dims"]["intelligibility"]["word_recall"] for f in base])
print("swing guides", {k: v for k, v in sw.items() if k.startswith("guide")})
