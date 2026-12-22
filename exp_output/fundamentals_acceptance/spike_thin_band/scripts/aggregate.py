"""Tables for spike_thin_band. Run from repo root: python3 aggregate.py > results/table.md"""
import json, statistics as st
F = "exp_output/fundamentals_acceptance"; T = f"{F}/spike_thin_band"; SJ = f"{F}/spike_jazz_words"
sw = json.load(open(f"{T}/results/swing.json")); sw.update(json.load(open(f"{SJ}/results/swing.json"))); sw.update(json.load(open(f"{F}/jazz/cover/results/swing_takes.json")))
vs = json.load(open(f"{T}/results/swing_vocal_swungscore.json")); vs.update(json.load(open(f"{T}/results/swing_vocal_straightscore.json")))
def med(x): return round(st.median(x), 3) if x else ""
def row(name, files, aas, swtags, vtags, guide):
    D = [json.load(open(f))["dims"] for f in files]
    r = [d["intelligibility"]["word_recall"] for d in D]
    g = [d["intelligibility"]["asr"]["gigaam"]["word_recall"] for d in D]; w = [d["intelligibility"]["asr"]["whisper"]["word_recall"] for d in D]
    sk = [d["completeness"]["skipped_lines"] for d in D]; kp = [d["melody"]["dtw_kappa"] for d in D]
    ac = [json.load(open(a))["line_coverage_mean"] for a in aas]
    s = [sw[t]["ratio"] if isinstance(sw.get(t), dict) else sw[t] for t in swtags if t in sw and sw[t] is not None]
    v = [vs[t]["ratio"] for t in vtags if t in vs and vs[t]["ratio"] is not None]
    gd = json.load(open(guide))["dims"]
    return (f'| {name} | {gd["intelligibility"]["word_recall"]} / {gd["completeness"]["skipped_lines"]} | {med(r)} ({min(r):.2f}-{max(r):.2f}) | '
            f'{med(g)} / {med(w)} | {med(sk)} | {med(kp)} | {med(ac)} | {med(s)} | {med(v)} |')
S = range(1, 9)
print("| arm | guide recall / skipped | cover recall median (range) | GigaAM / Whisper median | skipped (median) | kappa (median) | aas coverage (median) | cover swing probe (mix) | vocal swing (score-guided, separated vocal) |\n|---|---|---|---|---|---|---|---|---|")
print(row("baseline jazz (stored, band)", [f"{F}/jazz/cover/results/harness/cov_jazz_k3_s{s}.json" for s in S], [f"{F}/jazz/cover/aas/cov_jazz_k3_s{s}.json" for s in S],
          [f"cov_jazz_k3_s{s}" for s in S], [f"base_s{s}" for s in S], f"{F}/diagnosis_recall/guide_jazz.json"))
print(row("A1 vocal-only (jazz spike)", [f"{SJ}/results/harness/a1_k3_s{s}.json" for s in S], [f"{SJ}/aas/a1_k3_s{s}.json" for s in S],
          [f"a1_k3_s{s}" for s in S], [f"a1_s{s}" for s in S], f"{SJ}/results/guide_a1.json"))
print(row("A3 vocal-only straight (jazz spike)", [f"{SJ}/results/harness/a3_k3_s{s}.json" for s in S], [f"{SJ}/aas/a3_k3_s{s}.json" for s in S],
          [f"a3_k3_s{s}" for s in S], [f"a3_s{s}" for s in S], f"{SJ}/results/guide_a3.json"))
for m, nm in (("b1", "B1 bass + kit"), ("b2", "B2 kit only"), ("b3", "B3 full band -12 dB")):
    print(row(nm, [f"{T}/results/harness/{m}_k3_s{s}.json" for s in S], [f"{T}/aas/{m}_k3_s{s}.json" for s in S],
              [f"{m}_k3_s{s}" for s in S], [f"{m}_s{s}" for s in S], f"{T}/results/guide_{m}.json"))
print("\nper-seed recall:")
for m in ("b1", "b2", "b3"):
    print(m, [json.load(open(f"{T}/results/harness/{m}_k3_s{s}.json"))["dims"]["intelligibility"]["word_recall"] for s in S])
print("\nper-seed vocal swing:")
for m in ("base", "a1", "a3", "b1", "b2", "b3"):
    print(m, [vs[f"{m}_s{s}"]["ratio"] for s in S])
print("\nguide swing probe (mix):", {k: sw[k]["ratio"] for k in sw if k.startswith("guide")})
print("\nBLUES (K=3, `--acc none` vs baseline texture)")
print("| arm | guide recall / skipped | cover recall median (range) | GigaAM / Whisper median | skipped (median) | kappa (median) | aas coverage (median) |\n|---|---|---|---|---|---|---|")
def brow(name, files, aas, guide):
    D = [json.load(open(f))["dims"] for f in files]
    r = [d["intelligibility"]["word_recall"] for d in D]
    g = [d["intelligibility"]["asr"]["gigaam"]["word_recall"] for d in D]; w = [d["intelligibility"]["asr"]["whisper"]["word_recall"] for d in D]
    sk = [d["completeness"]["skipped_lines"] for d in D]; kp = [d["melody"]["dtw_kappa"] for d in D]
    ac = [json.load(open(a))["line_coverage_mean"] for a in aas]; gd = json.load(open(guide))["dims"]
    return f'| {name} | {gd["intelligibility"]["word_recall"]} / {gd["completeness"]["skipped_lines"]} | {med(r)} ({min(r):.2f}-{max(r):.2f}) | {med(g)} / {med(w)} | {med(sk)} | {med(kp)} | {med(ac)} |'
print(brow("baseline blues (stored, band)", [f"{F}/blues/cover/results/harness/cov_blues_k3_s{s}.json" for s in S], [f"{F}/blues/cover/aas/cov_blues_k3_s{s}.json" for s in S], f"{F}/diagnosis_recall/guide_blues.json"))
print(brow("blues vocal-only (`--acc none`)", [f"{T}/results/harness/bl_a1_k3_s{s}.json" for s in S], [f"{T}/aas/bl_a1_k3_s{s}.json" for s in S], f"{T}/results/guide_blues_none.json"))
print("per-seed blues vocal-only", [json.load(open(f"{T}/results/harness/bl_a1_k3_s{s}.json"))["dims"]["intelligibility"]["word_recall"] for s in S])
