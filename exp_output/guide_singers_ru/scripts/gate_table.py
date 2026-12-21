"""Gate table from this archive's probe outputs and harness JSONs.
Usage: gate_table.py ARCHIVE BUILD LABEL [LABEL ...]
Per label (BUILD_LABEL): the newest results/guide_pitch_motion_*.txt line, note_fidelity_*.json summary,
note_fidelity_vowels_*.json summary that has it, and results/harness_guides/guide_BUILD_LABEL.json.
Gates (from the guide-voice plan): in-note 8-20 c, vibrato 25-45 %, >= 95 % notes within 15 c, recall >= baseline."""
import json, re, sys
from pathlib import Path
G, b, labs = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
R = G / "results"
def newest(pat):
    return sorted(R.glob(pat), key=lambda p: p.stat().st_mtime, reverse=True)
def motion(k):
    for p in newest("guide_pitch_motion_*.txt"):
        for ln in p.read_text().splitlines():
            if ln.split()[:1] == [k]:
                m = re.search(r"med=\s*([\d.]+).*share>0.5:\s*([\d.]+)", ln)
                return float(m.group(1)), float(m.group(2))
    return None, None
def summ(pat, k):
    for p in newest(pat):
        j = json.loads(p.read_text())
        if k in j:
            return j[k]["summary"]
    return {}
print("| arm | in-note c | held w/ vib | within 15 c all / vowel frames | p95 dev c | GigaAM recall / cer | Whisper recall | kappa | ring dB | failed harness checks |")
print("|---|---|---|---|---|---|---|---|---|---|")
for a in labs:
    k = f"{b}_{a}"
    mv, vib = motion(k)
    nf, nfv = summ("note_fidelity_[!v]*.json", k), summ("note_fidelity_vowels_*.json", k)
    hj = R / f"harness_guides/guide_{k}.json"
    h = json.loads(hj.read_text()) if hj.exists() else None
    i = h["dims"]["intelligibility"] if h else {}
    fails = [c for c, v in h["gates"]["checks"].items() if v.get("pass") is False] if h else ["(no harness)"]
    f = lambda x, n=3: "-" if x is None else (f"{x:.{n}f}" if isinstance(x, float) else str(x))
    print(f"| {a} | {f(mv,1)} | {f(vib,2)} | {f(nf.get('share_within_15c'))} / {f(nfv.get('within15_vowel_frames'))} | "
          f"{f(nf.get('p95_abs_dev'),1)} | {f(i.get('word_recall'))} / {f(i.get('cer'))} | "
          f"{f(i.get('asr', {}).get('whisper', {}).get('word_recall'))} | {f(h['dims']['melody']['dtw_kappa'] if h else None)} | "
          f"{f(h['dims']['timbre']['peak_ringing_db'] if h else None, 1)} | {','.join(fails) or '-'} |")
