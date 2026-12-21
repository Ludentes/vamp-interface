"""Guide-gate table per arm and language from results/guide_pitch_motion_*.txt, results/note_fidelity_*.json and the
harness JSONs of the guides (results/harness_guides). Gates: in-note movement 8-20 c median; 25-45 % of held notes
with vibrato; |note median - score| <= 15 c on >= 95 % of notes; primary-ASR recall/CER no worse than the baseline
guide (EN Whisper, RU GigaAM). Usage: python guide_table.py > results/guide_gates.md"""
import json, re
from pathlib import Path
A = Path(__file__).resolve().parents[1]
pm, nf = {}, {}
for f in (A / "results").glob("guide_pitch_motion_*.txt"):
    for ln in f.read_text().splitlines():
        m = re.match(r"(\S+)\s+\S+\s+runs=\s*(\d+) in-note std cents med=\s*([\d.]+).*share>0.5: ([\d.]+)", ln)
        if m:
            pm[m.group(1)] = (float(m.group(3)), float(m.group(4)))
for f in (A / "results").glob("note_fidelity_*.json"):
    for k, v in json.loads(f.read_text()).items():
        nf[k] = v["summary"]
print("| guide | in-note cents | held notes vibrating | notes within 15 c | p95 abs dev c | ASR recall | ASR CER | kappa | "
      "movement | vibrato | notes | ASR | all |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for b in ("v3b_en_r1f", "v3b_ru_c1f"):
    base = None
    for arm in ("base", "pexp100", "pexp60", "pexp100vib"):
        k = f"{b}_{arm}"
        h = A / "results/harness_guides" / f"guide_{k}.json"
        if k not in pm or not h.exists():
            continue
        D = json.loads(h.read_text())["dims"]
        rec, cer, kap = D["intelligibility"]["word_recall"], D["intelligibility"]["cer"], D["melody"]["dtw_kappa"]
        if arm == "base":
            base = (rec, cer)
        g_mv = 8 <= pm[k][0] <= 20
        g_vb = 0.25 <= pm[k][1] <= 0.45
        g_nf = nf[k]["gate_pass"]
        g_asr = rec >= base[0] - 1e-9 or cer <= base[1] + 1e-9
        ok = lambda x: "pass" if x else "FAIL"
        print(f"| {k} | {pm[k][0]:.1f} | {pm[k][1]:.2f} | {nf[k]['share_within_15c']:.3f} | {nf[k]['p95_abs_dev']:.1f} | "
              f"{rec:.3f} | {cer:.3f} | {kap:.3f} | {ok(g_mv)} | {ok(g_vb)} | {ok(g_nf)} | {ok(g_asr)} | "
              f"{'-' if arm == 'base' else ok(g_mv and g_vb and g_nf and g_asr)} |")
