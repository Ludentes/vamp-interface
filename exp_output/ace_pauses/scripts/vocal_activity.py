"""Vocal activity from a source-separated vocal stem (Demucs htdemucs, GPU), replacing the Whisper-word proxy where
Whisper drops windows (RU: 5-10 hallucinated windows per song make the Whisper intro/gap numbers unreliable).

For each song: separate, take the vocal stem, frame RMS (50 ms hop), vocal active where RMS is within 30 dB of
the stem's 99th-percentile RMS (the "35 dB below peak" style threshold the mix metric uses, tightened because
separation leakage sits ~35-40 dB down), close holes < 0.3 s. Reports sep_voc_first_s, sep_voc_tail_s,
sep_voc_longest_gap_s (between active spans), sep_voc_gap_total_s (gaps > 4 s), sep_voc_active_s, and writes
them into the song's results/score/<tag>.json (keys prefixed sep_). Vocal stems are cached as .npz (git-ignored)
under audio/stems/.

Run: exp_output/ace_pauses/scripts/uvrun_sep.sh python -I exp_output/ace_pauses/scripts/vocal_activity.py <score_dir> [--force]
"""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[3]
A = ROOT / "exp_output/ace_pauses"


def activity(v, sr, rel_db=30.0, hop_s=0.05, min_gap=4.0, close=0.3):
    hop = int(sr * hop_s)
    n = len(v) // hop
    rms = np.sqrt(np.mean(v[: n * hop].reshape(n, hop) ** 2, axis=1) + 1e-12)
    db = 20 * np.log10(rms)
    ref = np.percentile(db, 99)
    act = db > ref - rel_db
    # close short holes
    idx = np.flatnonzero(act)
    spans = []
    if len(idx):
        s = idx[0]
        p = idx[0]
        for i in idx[1:]:
            if (i - p) * hop_s > close:
                spans.append((s * hop_s, (p + 1) * hop_s))
                s = i
            p = i
        spans.append((s * hop_s, (p + 1) * hop_s))
    spans = [(a, b) for a, b in spans if b - a >= 0.2]  # drop clicks
    dur = len(v) / sr
    if not spans:
        return {"sep_voc_first_s": None, "sep_voc_tail_s": None, "sep_voc_longest_gap_s": dur,
                "sep_voc_gap_total_s": dur, "sep_voc_active_s": 0.0, "sep_voc_gaps": []}
    gaps = [(round(spans[i][1], 2), round(spans[i + 1][0], 2)) for i in range(len(spans) - 1)]
    lens = [b - a for a, b in gaps]
    return {"sep_voc_first_s": round(spans[0][0], 2), "sep_voc_tail_s": round(dur - spans[-1][1], 2),
            "sep_voc_longest_gap_s": round(max(lens, default=0.0), 2),
            "sep_voc_gap_total_s": round(sum(l for l in lens if l > min_gap), 2),
            "sep_voc_active_s": round(sum(b - a for a, b in spans), 2),
            "sep_voc_gaps": [g for g in gaps if g[1] - g[0] > min_gap]}


def main():
    from demucs.pretrained import get_model
    from demucs.apply import apply_model
    score_dir = Path(sys.argv[1])
    force = "--force" in sys.argv
    model = get_model("htdemucs").cuda().eval()
    vi = model.sources.index("vocals")
    (A / "audio/stems").mkdir(parents=True, exist_ok=True)
    for f in sorted(score_dir.glob("*.json")):
        r = json.loads(f.read_text())
        if "sep_voc_first_s" in r and not force:
            continue
        stem = A / "audio/stems" / (f.stem + ".npz")
        if stem.exists():
            z = np.load(stem)
            v, sr = z["v"], int(z["sr"])
        else:
            y, sr = sf.read(r["audio"], always_2d=True)
            y = y.T.astype(np.float32)
            if sr != model.samplerate:
                import librosa
                y = librosa.resample(y, orig_sr=sr, target_sr=model.samplerate)
                sr = model.samplerate
            if y.shape[0] == 1:
                y = np.repeat(y, 2, 0)
            wav = torch.from_numpy(y).cuda()
            ref = wav.mean(0)
            wav = (wav - ref.mean()) / ref.std()
            with torch.no_grad():
                out = apply_model(model, wav[None], device="cuda", split=True, overlap=0.25)[0]
            out = out * ref.std() + ref.mean()
            v = out[vi].mean(0).cpu().numpy().astype(np.float32)
            np.savez_compressed(stem, v=v, sr=sr)
        r.update(activity(v, sr))
        f.write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f.stem, {k: r[k] for k in ("sep_voc_first_s", "sep_voc_longest_gap_s", "sep_voc_tail_s",
                                         "sep_voc_active_s")}, flush=True)


if __name__ == "__main__":
    main()
