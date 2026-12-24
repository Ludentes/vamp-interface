"""Does the cover sing late?  Time of every recognised letter in the covers against the same letter in the guide voice (CTC spikes, 40 ms grid), and the same for note starts by pitch.
  bash scripts/music_eval/uvrun.sh python scripts/number_guide/word_timing.py LAB_DIR ARM DRY_VOCAL.flac SHIFT_S OUT.json"""
import difflib, json, sys
from pathlib import Path
import librosa, numpy as np, torch
sys.path.insert(0, ".")
from scripts.music_eval import asr, audio as A
lab, arm, dry, shift, out = Path(sys.argv[1]), sys.argv[2], sys.argv[3], float(sys.argv[4]), sys.argv[5]
asr.gigaam_clip(np.zeros(16000, np.float32), "ru"); g = asr._M["v4_ctc"]; voc = g.decodings["raw"].tokenizer.vocab; dev = next(g.parameters()).device
def letters(v16):
    o = []; n = 20 * 16000
    for i in range(0, len(v16), n):
        c = v16[i:i + n]
        if len(c) < 8000: continue
        with torch.no_grad(): e, _ = g.forward(torch.from_numpy(c.astype(np.float32))[None].to(dev), torch.tensor([len(c)], device=dev)); k = g.heads["raw"](e.float())[0].argmax(-1).cpu().tolist()
        hop = len(c) / 16000 / len(k); prev = len(voc)
        for j, s in enumerate(k):
            if s != prev and s != len(voc) and voc[s] not in " ": o.append((voc[s], i / 16000 + j * hop))
            prev = s
    return o
d, _ = librosa.load(dry, sr=16000, mono=True); G = letters(d[int(shift * 16000):]); R = {"guide_letters": len(G), "guide_first": G[:24]}; per = {}
for s in range(1, 9):
    h = json.loads((lab / f"results/harness/{arm}_s{s}.json").read_text()); v = np.load(A.cache_dir() / "sep" / f"{h['sha256']}.npz")["vocal"]; L = letters(librosa.resample(v, orig_sr=A.SR, target_sr=16000))
    m = difflib.SequenceMatcher(None, "".join(x[0] for x in G), "".join(x[0] for x in L), autojunk=False); dt = np.array([L[b.b + k][1] - G[b.a + k][1] for b in m.get_matching_blocks() for k in range(b.size)]); dt = dt[abs(dt) < 1]; per[s] = [round(float(np.median(dt)), 3), round(float(np.percentile(dt, 10)), 3), round(float(np.percentile(dt, 90)), 3), len(dt)]
R["late_s_median_p10_p90_n"] = per; R["median_over_seeds"] = float(np.median([x[0] for x in per.values()])); json.dump(R, open(out, "w"), ensure_ascii=False, indent=1); print(json.dumps(R, ensure_ascii=False))
