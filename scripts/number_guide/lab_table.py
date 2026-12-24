"""Compare the arms of a cover_lab run with its base, seed by seed. Usage: lab_table.py OUT_DIR BASE ARM ...      Medians of 8 seeds; p = exact sign-flip test on the paired differences."""
import itertools, json, statistics as st, sys
from pathlib import Path
R = Path(sys.argv[1]); H = R / "results/harness"
K = {"recall": ("intelligibility", "word_recall"), "Whisper recall": ("intelligibility", "asr", "whisper", "word_recall"), "skipped lines": ("completeness", "skipped_lines"), "kappa": ("melody", "dtw_kappa"), "pitch acc": ("melody", "pitch_acc_50c"), "onset F1": ("melody", "onset_f1_100ms"), "ringing dB": ("timbre", "peak_ringing_db"), "HNR dB": ("timbre", "hf_hnr_db"), "clicks": ("artifacts", "clicks"), "SongEval": ("aesthetics", "songeval", "mean")}
def get(a, k):
    o = []
    for s in range(1, 9):
        d = json.loads((H / f"{a}_s{s}.json").read_text())["dims"]
        for x in k: d = (d or {}).get(x)
        o.append(None if d is None else float(d))
    return o
def p(d): t = abs(sum(d)); return sum(abs(sum(x * y for x, y in zip(d, z))) >= t - 1e-12 for z in itertools.product((1, -1), repeat=len(d))) / 2 ** len(d)
arms = sys.argv[2:]; print("| arm | " + " | ".join(K) + " |\n|" + "---|" * (len(K) + 1))
for a in arms:
    c = []
    for k in K.values():
        v, b = get(a, k), get(arms[0], k); q = [(x, y) for x, y in zip(v, b) if None not in (x, y)]
        c.append("-" if not q else f"{st.median(x for x, _ in q):.2f}" + ("" if a == arms[0] else f" (p {p([x - y for x, y in q]):.2f})"))
    print(f"| {a} | " + " | ".join(c) + " |")
print({a: [round(x, 2) for x in get(a, K["recall"])] for a in arms}, {a: sum(get(a, K["skipped lines"])) for a in arms})
