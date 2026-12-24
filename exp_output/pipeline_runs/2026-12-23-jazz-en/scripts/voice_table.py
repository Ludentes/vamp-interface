"""Beyond words: medians over the 8 seeds (range) of melody, timbre, artefact and listening-model measures. Usage: voice_table.py ARM..."""
import json, sys, statistics as st
from pathlib import Path
H = Path(__file__).resolve().parents[1] / "results"
K = [("melody", "pitch_acc_50c"), ("melody", "dtw_kappa"), ("melody", "onset_f1_100ms"), ("timbre", "peak_ringing_db"), ("timbre", "hf_hnr_db"), ("artifacts", "clicks"), ("aesthetics", "songeval.mean"), ("aesthetics", "audiobox.PQ")]
def get(d, a, b):
    for k in [a] + b.split("."): d = (d or {}).get(k)
    return d
print("| arm |", " | ".join(k for _, k in K), "|\n|" + "---|" * (len(K) + 1))
for a in sys.argv[1:]:
    fs = [H / f"harness/{a}_s{s}.json" for s in range(1, 9)] if not a.startswith("guide_") else [H / f"guides_asr/{a}.json"]
    D = [json.load(open(f))["dims"] for f in fs]; c = []
    for k in K:
        v = [x for x in (get(d, *k) for d in D) if x is not None]
        c.append("-" if not v else f"{st.median(v):.2f}" + (f" ({min(v):.2f}..{max(v):.2f})" if len(v) > 1 else ""))
    extra = "" if len(D) > 1 else f" recall {D[0]['intelligibility']['word_recall']:.2f} / Whisper {D[0]['intelligibility']['asr']['whisper']['word_recall']:.2f}, skipped {D[0]['completeness']['skipped_lines']}"
    print("|", a + extra, "|", " | ".join(c), "|")
