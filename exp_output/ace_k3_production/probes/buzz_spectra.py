"""metallic_buzz check: is K=3's high hf_hnr_db (4-8 kHz harmonic vs interharmonic energy of the separated vocal) a
real, K3-specific buzz or a detector reading? Uses the harness's own pipeline (cached separation, f0_track,
mask_to_segments, SP.timbre), so hf_hnr matches the harness JSON. Per file it also reports:
  hnr_steady / hnr_moving  hf_hnr on frames inside low-motion vs high-motion 300 ms windows (the detector's known
                           blind spot: vibrato and pitch drift smear high harmonics and lower it; review finding 7)
  hf_ratio_db              4-8 kHz energy relative to 0.3-4 kHz (more HF breath/noise -> lower hnr)
and writes a plot of the voiced-frame long-term spectrum 2-8 kHz (dB, each curve normalised at 1-2 kHz) and the
median harmonic comb profile (energy vs harmonic phase h - round(h), 4-8 kHz) for all files.
Usage (harness env): python buzz_spectra.py OUT_PREFIX label=audio ...   -> OUT_PREFIX.json, OUT_PREFIX.png"""
import json, sys
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))
from scripts.music_eval import pitch as P, spectral as SP  # noqa: E402
from scripts.music_eval.audio import SR, separate, vocal_segments  # noqa: E402


def analyse(audio):
    import librosa
    vocal, _ = separate(audio)
    segs = vocal_segments(vocal, SR)
    f0, _ = P.f0_track(vocal, SR)
    f0v = P.mask_to_segments(f0, segs)
    tim = SP.timbre(vocal, f0v, SR)
    n_fft, hop = 2048, 512
    S = np.abs(librosa.stft(vocal, n_fft=n_fft, hop_length=hop)) ** 2
    fr = librosa.fft_frequencies(sr=SR, n_fft=n_fft)
    t = np.arange(S.shape[1]) * hop / SR
    idx = np.clip(np.round(t / 0.01).astype(int), 0, len(f0v) - 1)
    f = f0v[idx]
    tot = S.sum(0)
    keep = ~np.isnan(f) & (tot > np.percentile(tot, 30))
    # pitch motion per frame: std (cents) of f0 over +-150 ms around the frame (10 ms f0 hop)
    cents = 1200 * np.log2(f0v / 440.0)
    mot = np.full(len(t), np.nan)
    for k in np.where(keep)[0]:
        c = cents[max(0, idx[k] - 15):idx[k] + 15]
        c = c[~np.isnan(c)]
        if len(c) >= 20:
            mot[k] = np.std(c - np.polyval(np.polyfit(np.arange(len(c)), c, 1), np.arange(len(c))))
    hf = (fr >= 4000) & (fr < 8000)

    def hnr_frames(mask):
        vals = []
        for k in np.where(mask)[0]:
            h = fr[hf] / f[k]
            on = np.abs(h - np.round(h)) < 0.15
            if on.sum() and (~on).sum():
                vals.append(10 * np.log10((S[hf, k][on].mean() + 1e-15) / (S[hf, k][~on].mean() + 1e-15)))
        return vals
    m_ok = keep & ~np.isnan(mot)
    thr = np.nanmedian(mot[m_ok]) if m_ok.any() else np.nan
    steady, moving = hnr_frames(m_ok & (mot <= thr)), hnr_frames(m_ok & (mot > thr))
    # comb profile: mean energy (dB rel. mean) per harmonic-phase bin over voiced frames, 4-8 kHz
    bins = np.linspace(-0.5, 0.5, 21)
    acc, cnt = np.zeros(20), np.zeros(20)
    for k in np.where(keep)[0][::4]:
        h = fr[hf] / f[k]
        ph = h - np.round(h)
        e = S[hf, k] / (S[hf, k].mean() + 1e-15)
        b = np.clip(np.digitize(ph, bins) - 1, 0, 19)
        np.add.at(acc, b, e); np.add.at(cnt, b, 1)
    comb = 10 * np.log10(acc / np.maximum(cnt, 1) + 1e-15)
    ltas = 10 * np.log10(S[:, keep].mean(1) + 1e-15)
    ref = ltas[(fr >= 1000) & (fr < 2000)].mean()
    band = (fr >= 2000) & (fr < 8000)
    return {"hf_hnr_db": tim.get("hf_hnr_db"), "hf_ratio_db": tim.get("hf_ratio_db"),
            "peak_ringing_db": tim.get("peak_ringing_db"), "voiced_frames": int(keep.sum()),
            "motion_median_cents": round(float(thr), 2),
            "hnr_steady": round(float(np.median(steady)), 2) if steady else None,
            "hnr_moving": round(float(np.median(moving)), 2) if moving else None,
            "comb_db": [round(float(x), 2) for x in comb],
            "_ltas": (fr[band].tolist(), (ltas[band] - ref).tolist())}


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out, res = Path(sys.argv[1]), {}
    for arg in sys.argv[2:]:
        lab, audio = arg.split("=", 1)
        res[lab] = analyse(audio)
        print(lab, {k: v for k, v in res[lab].items() if not k.startswith("_") and k != "comb_db"}, flush=True)
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    cmap = plt.get_cmap("tab20")
    for i, (lab, r) in enumerate(res.items()):
        x, y = r["_ltas"]
        sty = dict(color=cmap(i % 20), lw=1.6 if ("guide" in lab or "plain" in lab) else 1,
                   ls="--" if ("guide" in lab or "plain" in lab) else ("-" if "K3" in lab else ":"))
        ax[0].plot(x, np.convolve(y, np.ones(5) / 5, mode="same"), label=f"{lab} (hnr {r['hf_hnr_db']})", **sty)
        ax[1].plot(np.linspace(-0.475, 0.475, 20), r["comb_db"], label=lab, **sty)
    ax[0].set_xlabel("Hz"); ax[0].set_ylabel("dB re 1-2 kHz"); ax[0].set_title("separated vocal LTAS, voiced frames")
    ax[1].set_xlabel("harmonic phase (h - round h), 4-8 kHz"); ax[1].set_ylabel("dB re band mean")
    ax[1].set_title("harmonic comb profile (peak at 0 = harmonic energy)")
    for a in ax:
        a.legend(fontsize=7); a.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out.with_suffix(".png"), dpi=110)
    out.with_suffix(".json").write_text(json.dumps({k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")}
                                                    for k, v in res.items()}, indent=1))
    np.savez_compressed(out.with_suffix(".ltas.npz"), **{k: np.array(v["_ltas"]) for k, v in res.items()})


if __name__ == "__main__":
    main()
