"""Structure, room (reverb), timbre (metallic/harsh) and artifacts (clicks).

Structure (vocal-activity spans of the separated vocal; mix level for dead air):
  intro_s / outro_s          start to first vocal / last vocal to end
  longest_vocal_gap_s        longest gap between vocal spans (first to last vocal)
  vocal_gaps_over_3s         count of such gaps
  vocal_gap_time_over_1p5s   summed length of gaps > 1.5 s
  longest_dead_air_s         longest stretch where the whole mix is below -45 dBFS (true silence), anywhere
  tail_fade_db               level of the last 1 s minus the median 1 s level of the last 10 s (0 = hard stop)

Room, on the wet separated vocal, at phrase ends (a vocal span followed by >= 0.4 s without vocal):
  decay_ms                   median time from the last frame within 6 dB of the phrase's level (p90 of its last
                             0.5 s) to the first frame 25 dB below it, capped at 1500 ms. Dry ~ <150 ms.
  tail_db                    median energy in 50-350 ms after the phrase end relative to the 300 ms before
                             (method of exp_output/music_symbolic/ru_diction/probes/timbre.py).

Timbre, on voiced vocal frames (crepe f0):
  hf_hnr_db                  4-8 kHz energy per bin within +-15 % of a harmonic vs between harmonics
                             (timbre.py). Natural voice has breath noise up high; a buzzy vocoder is too harmonic.
  lf_hnr_db                  same over 0.3-4 kHz; inharmonic partials (ring modulation) lower it.
  flatness_4_8k              spectral flatness 4-8 kHz (low = tonal/peaky).
  peak_ringing_db            long-term spectrum 2-8 kHz minus its ~270 Hz moving average, max: narrow fixed
                             resonances (comb filters, metallic reverb) give tall peaks.
  hf_ratio_db                4-8 kHz energy relative to 0.3-4 kHz.

Artifacts (file at its native rate, every channel): clicks = samples whose order-24 LPC residual (fitted per 2048-sample
block) exceeds 30x the block's robust residual scale (1.4826 x median |e|) and 0.01 absolute, merged within 10 ms
(classical declicker detection). v1 (|diff| > 120x local median, from scripts/music_pipeline_shard) found 8 of 25
injected clicks and fired on clean songs; v2 found 25/25 with 0 false hits on the clean reference
(probes/click_detector_probe.py). Clipped samples counted per channel.
"""
from __future__ import annotations

import numpy as np

from .audio import frame_db


def structure(segs, mix: np.ndarray, sr: int) -> dict:
    dur = len(mix) / sr
    out = {"duration_s": round(dur, 2)}
    if segs:
        gaps = [segs[i + 1][0] - segs[i][1] for i in range(len(segs) - 1)]
        out.update(intro_s=round(segs[0][0], 2), outro_s=round(dur - segs[-1][1], 2),
                   longest_vocal_gap_s=round(max(gaps), 2) if gaps else 0.0,
                   vocal_gaps_over_3s=int(sum(g > 3 for g in gaps)),
                   vocal_gap_time_over_1p5s=round(float(sum(g for g in gaps if g > 1.5)), 2),
                   vocal_time_s=round(float(sum(b - a for a, b in segs)), 2))
    else:   # no vocal at all: the whole song is intro and gap (review finding 4: None used to skip the gates)
        out.update(intro_s=round(dur, 2), outro_s=round(dur, 2), longest_vocal_gap_s=round(dur, 2), vocal_gaps_over_3s=1,
                   vocal_gap_time_over_1p5s=round(dur, 2), vocal_time_s=0.0)
    db = frame_db(mix, sr, win_s=0.1, hop_s=0.05)
    silent = db < -45
    loud = np.where(~silent)[0]
    lead = int(loud[0]) if len(loud) else len(silent)
    trail = int(len(silent) - 1 - loud[-1]) if len(loud) else 0   # all silent: counted once, as leading
    run, best = 0, 0
    for s in silent[lead:len(silent) - trail]:      # internal only; leading/trailing silence reported apart
        run = run + 1 if s else 0
        best = max(best, run)
    out["longest_dead_air_s"] = round(best * 0.05, 2)
    out["leading_silence_s"] = round(lead * 0.05, 2)
    out["trailing_silence_s"] = round(trail * 0.05, 2)
    w = sr
    if len(mix) > 10 * w:
        lv = [20 * np.log10(np.sqrt(np.mean(mix[i:i + w] ** 2)) + 1e-9) for i in range(len(mix) - 10 * w, len(mix) - w + 1, w // 2)]
        out["tail_fade_db"] = round(float(lv[-1] - np.median(lv)), 1)
    return out


def room(vocal: np.ndarray, segs, sr: int) -> dict:
    """Reverb at phrase ends, overall and time-resolved (a late build-up is a separate failure: Kirill on the RU ACE
    picks, "a bit much reverb closer to the end"). Early = phrase ends in the first half of the vocal span (first
    to last vocal), late = in its final third; profile = (time, decay_ms, tail_db) for every phrase end."""
    hop = int(0.005 * sr) / sr                            # frame_db hops int(hop_s*sr) samples (review finding 5)
    db = frame_db(vocal, sr, win_s=0.02, hop_s=0.005)
    ends = []                                              # (t_end_s, decay_ms, tail_db or None)
    for i, (a, b) in enumerate(segs):
        nxt = segs[i + 1][0] if i + 1 < len(segs) else len(vocal) / sr
        if b - a < 0.5 or nxt - b < 0.4:
            continue
        ia, ib = int(max(a, b - 0.5) / hop), int(b / hop)
        lvl = np.percentile(db[ia:ib], 90) if ib > ia else None
        if lvl is None or lvl < -50:
            continue
        seg = db[ia:int(min(nxt, b + 1.5) / hop)]
        above = np.where(seg >= lvl - 6)[0]
        if not len(above):
            continue
        k0 = above[-1]
        below = np.where(seg[k0:] <= lvl - 25)[0]
        dec = min(1500.0, (below[0] if len(below) else len(seg) - k0) * hop * 1000)
        e = int((ia * hop + (k0 + 1) * hop) * sr)           # the 'end' = last frame within 6 dB
        w = int(0.3 * sr)
        tail = None
        if e - w >= 0 and e + int(0.05 * sr) + w <= len(vocal):
            before = np.mean(vocal[e - w:e] ** 2)
            after = np.mean(vocal[e + int(0.05 * sr):e + int(0.05 * sr) + w] ** 2)
            tail = float(10 * np.log10((after + 1e-15) / (before + 1e-15)))
        ends.append((e / sr, dec, tail))
    med = lambda v: round(float(np.median(v)), 1) if len(v) else None
    out = {"decay_ms": med([d for _, d, _ in ends]), "tail_db": med([t for _, _, t in ends if t is not None]),
           "phrase_ends": len(ends)}
    if segs and ends:
        v0, v1 = segs[0][0], segs[-1][1]
        early = [d for t, d, _ in ends if t < v0 + (v1 - v0) / 2]
        late = [d for t, d, _ in ends if t >= v0 + 2 * (v1 - v0) / 3]
        out.update(decay_ms_early=med(early), decay_ms_late=med(late), phrase_ends_late=len(late),
                   tail_db_late=med([t for t_, _, t in ends if t is not None and t_ >= v0 + 2 * (v1 - v0) / 3]))
        out["decay_late_minus_early_ms"] = (round(out["decay_ms_late"] - out["decay_ms_early"], 1)
                                            if early and late else None)
    out["profile"] = [[round(t, 2), round(d, 1), None if x is None else round(x, 2)] for t, d, x in ends]
    return out


def timbre(vocal: np.ndarray, f0: np.ndarray, sr: int, f0_hop_s: float = 0.01) -> dict:
    import librosa
    from scipy.ndimage import uniform_filter1d
    n_fft, hop = 2048, 512        # 46 ms frames: 93 ms smeared vibrato at high harmonics (review finding 7)
    S = np.abs(librosa.stft(vocal, n_fft=n_fft, hop_length=hop)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    t = np.arange(S.shape[1]) * hop / sr
    idx = np.clip(np.round(t / f0_hop_s).astype(int), 0, len(f0) - 1)
    f = f0[idx]
    tot = S.sum(0)
    keep = ~np.isnan(f) & (tot > np.percentile(tot, 30))
    if keep.sum() < 20:
        return {"voiced_frames": int(keep.sum())}
    hf = (freqs >= 4000) & (freqs < 8000)
    lf = (freqs >= 300) & (freqs < 4000)

    def hnr(band):
        vals = []
        for k in np.where(keep)[0]:
            h = freqs[band] / f[k]
            on = np.abs(h - np.round(h)) < 0.15
            if on.sum() and (~on).sum():
                e_on, e_off = S[band, k][on].sum() / on.sum(), S[band, k][~on].sum() / (~on).sum()
                vals.append(10 * np.log10((e_on + 1e-15) / (e_off + 1e-15)))
        return float(np.median(vals)) if vals else None

    Sk = S[:, keep]
    ratio = 10 * np.log10((Sk[hf].sum(0) + 1e-15) / (Sk[lf].sum(0) + 1e-15))
    flat = np.exp(np.mean(np.log(Sk[hf] + 1e-15), 0)) / (np.mean(Sk[hf], 0) + 1e-15)
    ltas = 10 * np.log10(Sk.mean(1) + 1e-15)
    band = (freqs >= 2000) & (freqs < 8000)
    sm = uniform_filter1d(ltas, size=25)
    r2 = lambda v: None if v is None else round(v, 2)
    return {"hf_hnr_db": r2(hnr(hf)), "lf_hnr_db": r2(hnr(lf)),
            "flatness_4_8k": round(float(np.median(flat)), 4), "peak_ringing_db": round(float(np.max((ltas - sm)[band])), 2),
            "hf_ratio_db": round(float(np.median(ratio)), 2), "voiced_frames": int(keep.sum())}


def clicks(x: np.ndarray, sr: int, k: float = 30.0, order: int = 24, block: int = 2048) -> list[float]:
    """x: (n,) or (n, channels). See the module docstring (artifacts)."""
    import librosa
    from scipy.signal import lfilter
    x = x[:, None] if x.ndim == 1 else x
    rng = np.random.default_rng(0)
    ev = []
    for ch in x.T.astype(np.float64):
        for b0 in range(0, len(ch), block):
            s0 = max(0, b0 - order)            # prepend `order` samples of context so every sample is tested
            seg = ch[s0:b0 + block]
            skip = b0 - s0 if b0 else order    # (only the file's first `order` samples go untested)
            if len(seg) - skip < 100 or np.max(np.abs(seg)) < 1e-3:
                continue
            try:
                a = librosa.lpc(seg + 1e-9 * rng.standard_normal(len(seg)), order=order)
            except Exception:  # noqa: BLE001  (singular block)
                continue
            e = lfilter(a, [1.0], seg)[skip:]
            sc = 1.4826 * np.median(np.abs(e)) + 1e-9
            hits = np.where((np.abs(e) > k * sc) & (np.abs(e) > 0.01))[0]
            ev += list((s0 + skip + hits) / sr)
    ev.sort()
    out, last = [], -1.0
    for t in ev:
        if t - last > 0.01:
            out.append(round(float(t), 3))
        last = t
    return out


def artifacts(path: str) -> dict:
    import soundfile as sf
    x, sr = sf.read(str(path), always_2d=True, dtype="float32")
    ev = clicks(x, sr)
    minutes = len(x) / sr / 60
    return {"clicks": len(ev), "clicks_per_min": round(len(ev) / max(minutes, 1e-6), 2), "click_times": ev[:20],
            "clipped_samples": int(np.sum(np.abs(x) >= 0.999))}


def _block_db(y: np.ndarray, sr: int, block_s: float = 1.0) -> np.ndarray:
    n = int(block_s * sr)
    k = len(y) // n
    if k == 0:
        return np.array([])
    p = np.mean(y[:k * n].reshape(k, n) ** 2, axis=1)
    return 10 * np.log10(p + 1e-12)


def start(mix: np.ndarray, vocal: np.ndarray, segs, sr: int) -> dict:
    """Slow start / energy arc ("the first 40 seconds of very little").

      first_vocal_s            time of the first vocal span
      start_mix_rel_db_{30,40} power-mean level of the mix over the first 30/40 s minus the 75th percentile of the
                               song's 1-s levels (dB; 0 = as loud as a typical loud part, -6 = clearly quiet)
      start_vocal_rel_db_40    same on the separated vocal (silence counts: a late or quiet vocal both lower it)
      start_onset_ratio_30     onset rate (librosa onsets on the mix) in the first 30 s / rate in the rest
      arc_db                   10-s block levels relative to the song's p75 (the loudness contour)
    """
    import librosa
    dur = len(mix) / sr
    out = {"first_vocal_s": round(segs[0][0], 2) if segs else round(dur, 2)}
    for name, y in (("mix", mix), ("vocal", vocal)):
        lv = _block_db(y, sr)
        if not len(lv):
            continue
        p75 = np.percentile(lv, 75)
        for w in ((30, 40) if name == "mix" else (40,)):
            if dur >= w + 10:
                seg = y[: int(w * sr)]
                out[f"start_{name}_rel_db_{w}"] = round(float(10 * np.log10(np.mean(seg ** 2) + 1e-12) - p75), 2)
        if name == "mix":
            blocks = _block_db(y, sr, 10.0)
            out["arc_db"] = [round(float(b - p75), 1) for b in blocks]
    y22 = librosa.resample(mix, orig_sr=sr, target_sr=22050)
    on = librosa.onset.onset_detect(y=y22, sr=22050, units="time", backtrack=False)
    if dur >= 45:
        a = np.sum(on < 30) / 30.0
        b = np.sum(on >= 30) / (dur - 30)
        out["start_onset_ratio_30"] = round(float(a / b), 3) if b > 0 else None
    return out
