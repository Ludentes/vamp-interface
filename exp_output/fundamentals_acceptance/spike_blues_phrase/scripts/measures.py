"""Per-arm table, seed-paired diffs vs T90L (exact sign-flip), line timing, ACE path frames per line and dropouts.
Usage: .venv-music/bin/python measures.py  -> results/summary.md"""
import itertools, json, re, subprocess, statistics as st
from pathlib import Path
R = Path("/home/newub/w/vamp-interface"); F = R / "exp_output/fundamentals_acceptance"; S = F / "spike_blues_phrase"; T = F / "spike_blues_tempo"
ARMS = {"t90l": (T, "blues_t90"), "p60": (S, "blues_p60"), "p76": (S, "blues_p76"), "p90": (S, "blues_p90")}
med = st.median
out = []
def p(*x): out.append(" ".join(str(i) for i in x))

H, D = {}, {}
for a in ARMS:
    D[a] = {}
    for s in range(1, 9):
        d = json.load(open(S / f"results/harness/{a}_s{s}.json"))["dims"]; i, c = d["intelligibility"], d["completeness"]
        aas = json.load(open(S / f"aas/{a}_s{s}.json"))
        D[a][s] = dict(rec=i["word_recall"], wh=i["asr"]["whisper"]["word_recall"], skip=c["skipped_lines"], kappa=d["melody"].get("dtw_kappa"),
                       aas=aas["line_coverage_mean"], frames=[l["path_frames"] for l in aas["lines"] if not l["is_tag"]],
                       cov=c["by_asr"]["gigaam"]["lines"])
    H[a] = json.load(open(S / f"results/swing_{a}.json"))
p("## Arms\n")
p("| arm | recall per seed | recall median | Whisper median | skipped median | kappa median | aas coverage median | mix swing median |")
p("|" + "---|" * 8)
for a, v in D.items():
    g = lambda f: [v[s][f] for s in range(1, 9)]
    p(f"| {a} | " + " ".join(f"{x:.2f}" for x in g("rec")) + f" | {med(g('rec')):.3f} | {med(g('wh')):.3f} | {med(g('skip')):.1f} | {med(g('kappa')):.2f} | {med(g('aas')):.3f} | "
      + f"{med(x['ratio'] for x in H[a].values() if x['ratio']):.2f} |")

def perm_p(d):
    obs = abs(sum(d)); n = 0
    for sg in itertools.product((1, -1), repeat=len(d)): n += abs(sum(s * x for s, x in zip(sg, d))) >= obs - 1e-12
    return n / 2 ** len(d)
p("\n## Paired against t90l (arm - t90l, per seed; three tests, raw p)\n")
p("| arm | diffs s1..s8 | median | mean | better / worse | sign-flip p |\n|---|---|---|---|---|---|")
for a in ("p60", "p76", "p90"):
    d = [D[a][s]["rec"] - D["t90l"][s]["rec"] for s in range(1, 9)]
    p(f"| {a} | " + " ".join(f"{x:+.2f}" for x in d) + f" | {med(d):+.3f} | {st.mean(d):+.3f} | {sum(x>0 for x in d)} / {sum(x<0 for x in d)} | {perm_p(d):.3f} |")
old = [json.load(open(T / f"results/harness/t90_s{s}.json"))["dims"]["intelligibility"]["word_recall"] for s in range(1, 9)]
p(f"\nT90L local median {med(D['t90l'][s]['rec'] for s in range(1,9)):.3f} vs stored shard T90 {med(old):.3f}.")

p("\n## Line timing (score.json of each build; seconds first to last sung note per line, notes per second within it)\n")
p("| arm | bpm | slot s | sung span s per line 1..9 | median span | notes per line | notes/s per line 1..9 | median notes/s |\n|" + "---|" * 8)
for a, (base, name) in ARMS.items():
    g = json.load(open(base / f"guides/{name}_tr1_pexp60fixvib_acc-none.json")); beat = 60 / g["bpm"]
    L = {}
    for n in json.load(open(base / f"builds/{name}_tr1_pexp60fixvib/logs/score.json"))["vocal"]:
        if n["kind"] != "breath": L.setdefault(n["line"], []).append((n["onset_q"] * beat, (n["onset_q"] + n["dur_q"]) * beat))
    sp = [max(b for _, b in L[k]) - min(a_ for a_, _ in L[k]) for k in sorted(L)]; nn = [len(L[k]) for k in sorted(L)]
    p(f"| {a} | {g['bpm']} | {16*beat:.1f} | " + " ".join(f"{x:.1f}" for x in sp) + f" | {med(sp):.1f} | {sum(nn)} | " + " ".join(f"{n/x:.2f}" for n, x in zip(nn, sp)) + f" | {med(n/x for n, x in zip(nn, sp)):.2f} |")

p("\n## Per line: GigaAM coverage (median over seeds) / skipped seeds / ACE path frames (median)\n")
p("| line | " + " | ".join(ARMS) + " |\n|" + "---|" * 5)
for i in range(9):
    p(f"| {i+1} | " + " | ".join(f"{med(D[a][s]['cov'][i]['coverage'] for s in range(1,9)):.2f} / {sum(D[a][s]['cov'][i]['status']=='skipped' for s in range(1,9))} / {med(D[a][s]['frames'][i] for s in range(1,9)):.0f}" for a in ARMS) + " |")
p("| all, median frames | " + " | ".join(f"{med(f for s in range(1,9) for f in D[a][s]['frames']):.0f}" for a in ARMS) + " |")

p("\n## Dropouts (diagnosis_recall/dropouts.py: >= 150 ms, 30 dB under the take median, first and last 2 s ignored)\n")
p("| files | takes with a dropout | total silent s (8 takes) | median silent s per take | guide dropouts | guide silent s |\n|---|---|---|---|---|---|")
def drops(files):
    r = subprocess.run([str(R / ".venv-music/bin/python"), "-I", str(F / "diagnosis_recall/dropouts.py"), *files], capture_output=True, text=True, check=True).stdout
    return r, [[(float(a), float(b)) for a, b in re.findall(r"([\d.]+)-([\d.]+)s", l.split("|", 1)[1])] for l in r.strip().splitlines()]
raw = ""
for a, (base, name) in ARMS.items():
    r, d = drops([json.load(open(S / f"takes/{a}_s{s}.json"))["audio"] for s in range(1, 9)]); raw += r
    r2, d2 = drops([json.load(open(base / f"guides/{name}_tr1_pexp60fixvib_acc-none_full.json"))["audio"]]); raw += r2
    tot = [sum(b - a_ for a_, b in x) for x in d]
    p(f"| {a} | {sum(bool(x) for x in d)} / 8 | {sum(tot):.1f} | {med(tot):.1f} | {len(d2[0])} | {sum(b - a_ for a_, b in d2[0]):.1f} |")
(S / "results/dropouts.txt").write_text(raw)
(S / "results/summary.md").write_text("\n".join(out) + "\n")
print("\n".join(out))
