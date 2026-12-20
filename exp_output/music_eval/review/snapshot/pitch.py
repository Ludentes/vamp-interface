"""Vocal f0, register and melody fidelity against a score MIDI.

f0: torchcrepe ('full', 10 ms hop, 16 kHz, Viterbi decoding) on the separated vocal; a frame is voiced when crepe's
periodicity >= VOICED_P and the frame lies inside a vocal-activity span. Falls back to librosa pYIN without torch.

Melody fidelity (score = monophonic vocal MIDI, times in seconds through the file's tempo map):
  1. transposition: the semitone shift (-12..+12) that maximises the overlap of the score's and the vocal's
     duration-weighted pitch histograms (reported, not removed from the raw numbers);
  2. alignment: DTW (librosa, Sakoe-Chiba band) on 50 ms frames, cost = pitch-class distance between vocal and
     transposed score, 0.5 for voiced-vs-rest, 0 for rest-vs-rest;
  3. on the aligned score-note frames:
       pitch_acc_50c        |f0 - score| < 50 cents, no transposition removed (catches a key change),
       pitch_acc_50c_transp same after the estimated transposition (melody shape in any key),
       chroma_acc_50c       octave-invariant, no transposition (catches octave displacement as fine),
       voicing_recall       share of score-note frames the vocal is voiced on;
  4. onset F1 (100 ms) between score onsets and vocal note onsets (f0 segmentation) after only a global time
     offset (no warp), so warping cannot manufacture it; plus the DTW path's local tempo spread.
"""
from __future__ import annotations

import numpy as np

HOP_S = 0.01
VOICED_P = 0.5


def f0_track(vocal: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """(f0_hz with nan when unvoiced, periodicity) at HOP_S."""
    import librosa
    y16 = librosa.resample(vocal, orig_sr=sr, target_sr=16000).astype(np.float32)
    try:
        import torch
        import torchcrepe
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        x = torch.from_numpy(y16)[None]
        f0, per = torchcrepe.predict(x, 16000, hop_length=160, fmin=65.0, fmax=1100.0, model="full",
                                     decoder=torchcrepe.decode.viterbi, return_periodicity=True, batch_size=1024,
                                     device=dev)
        per = torchcrepe.filter.median(per, 3)
        f0, per = f0[0].cpu().numpy(), per[0].cpu().numpy()
    except ImportError:
        f0, vflag, vprob = librosa.pyin(y16, fmin=65, fmax=1100, sr=16000, frame_length=1024, hop_length=160)
        per = np.where(vflag, vprob, 0.0)
    f0 = np.where(per >= VOICED_P, f0, np.nan)
    return f0.astype(np.float64), per


def mask_to_segments(f0: np.ndarray, segs: list[tuple[float, float]]) -> np.ndarray:
    keep = np.zeros(len(f0), bool)
    for a, b in segs:
        keep[int(a / HOP_S):int(b / HOP_S) + 1] = True
    return np.where(keep, f0, np.nan)


def midi_name(m: float) -> str:
    names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
    r = int(round(m))
    return f"{names[r % 12]}{r // 12 - 1}"


def register(f0: np.ndarray) -> dict:
    v = f0[~np.isnan(f0)]
    if len(v) < 50:
        return {"voiced_s": round(len(v) * HOP_S, 2)}
    m = 69 + 12 * np.log2(v / 440.0)
    q = {k: float(np.percentile(m, p)) for k, p in (("p10", 10), ("median", 50), ("p90", 90), ("p95", 95))}
    return {"voiced_s": round(len(v) * HOP_S, 2),
            **{f"f0_{k}_midi": round(x, 2) for k, x in q.items()},
            **{f"f0_{k}_note": midi_name(x) for k, x in q.items()},
            "f0_median_hz": round(float(np.median(v)), 1),
            "share_above_E5": round(float(np.mean(m > 76)), 3), "share_above_A5": round(float(np.mean(m > 81)), 3)}


def read_midi_notes(path: str) -> list[tuple[float, float, int]]:
    """Notes (start_s, end_s, pitch) of the track with the most notes, in seconds through the tempo map."""
    import mido
    mf = mido.MidiFile(path)
    tempo_map = []                                    # (tick, tempo) from all tracks (format 1 keeps them in 0)
    for tr in mf.tracks:
        t = 0
        for msg in tr:
            t += msg.time
            if msg.type == "set_tempo":
                tempo_map.append((t, msg.tempo))
    tempo_map.sort()
    if not tempo_map or tempo_map[0][0] > 0:
        tempo_map.insert(0, (0, 500000))

    def sec(tick):
        s, last_t, last_tempo = 0.0, 0, 500000
        for tt, tempo in tempo_map:
            if tt > tick:
                break
            s += (tt - last_t) * last_tempo / mf.ticks_per_beat / 1e6
            last_t, last_tempo = tt, tempo
        return s + (tick - last_t) * last_tempo / mf.ticks_per_beat / 1e6

    best = []
    for tr in mf.tracks:
        t, on, notes = 0, {}, []
        for msg in tr:
            t += msg.time
            if msg.type == "note_on" and msg.velocity > 0:
                on[msg.note] = t
            elif msg.type in ("note_off", "note_on") and msg.note in on:
                st = on.pop(msg.note)
                notes.append((sec(st), sec(t), msg.note))
        if len(notes) > len(best):
            best = notes
    return sorted(best)


def score_contour(notes, n_frames: int, hop: float) -> np.ndarray:
    c = np.full(n_frames, np.nan)
    for a, b, p in notes:
        c[int(round(a / hop)):int(round(b / hop))] = p
    return c


def _transposition(vm: np.ndarray, sc: np.ndarray) -> int:
    hv = np.histogram(vm[~np.isnan(vm)], bins=np.arange(30, 100))[0].astype(float)
    hs = np.histogram(sc[~np.isnan(sc)], bins=np.arange(30, 100))[0].astype(float)
    if hv.sum() == 0 or hs.sum() == 0:
        return 0
    hv /= hv.sum(); hs /= hs.sum()
    best, bk = -1.0, 0
    for k in range(-12, 13):
        o = np.minimum(hv, np.roll(hs, k)).sum()
        if o > best + 1e-9 or (abs(o - best) < 1e-9 and abs(k) < abs(bk)):
            best, bk = o, k
    return bk


def _onsets_from_f0(vm: np.ndarray, hop: float) -> np.ndarray:
    on, prev, run_start = [], np.nan, None
    for i, m in enumerate(vm):
        if np.isnan(m):
            prev = np.nan
            continue
        if np.isnan(prev):
            on.append(i)
        elif abs(m - prev) > 0.7:
            # a pitch step that holds for 50 ms
            seg = vm[i:i + int(0.05 / hop)]
            if len(seg) and np.nanmedian(np.abs(seg - prev)) > 0.7:
                on.append(i)
        prev = m if np.isnan(prev) or abs(m - prev) <= 0.7 else np.nanmedian(vm[i:i + 5])
    on = np.array(on) * hop
    if len(on) > 1:   # merge onsets closer than 80 ms
        keep = [on[0]]
        for t in on[1:]:
            if t - keep[-1] >= 0.08:
                keep.append(t)
        on = np.array(keep)
    return on


def _f1(ref: np.ndarray, est: np.ndarray, tol: float = 0.1) -> float:
    if not len(ref) or not len(est):
        return 0.0
    used, tp = set(), 0
    for r in ref:
        j = np.argmin(np.abs(est - r))
        cands = [k for k in np.argsort(np.abs(est - r))[:3] if abs(est[k] - r) <= tol and k not in used]
        if cands:
            used.add(cands[0]); tp += 1
    p, rc = tp / len(est), tp / len(ref)
    return 0.0 if p + rc == 0 else 2 * p * rc / (p + rc)


def dtw_cost(score: np.ndarray, voc: np.ndarray) -> np.ndarray:
    """Rows = score frames, cols = vocal frames. Pitch-class distance / 3 capped at 1 when both voiced, 0.5 when
    exactly one is, 0 when both are rests."""
    s, v = score[:, None], voc[None, :]
    sn, vn = np.isnan(s), np.isnan(v)
    d = np.abs(((np.nan_to_num(v) - np.nan_to_num(s)) + 6) % 12 - 6)
    C = np.minimum(d / 3.0, 1.0)
    C = np.where(sn & vn, 0.0, np.where(sn | vn, 0.5, C))
    return C


def melody(f0: np.ndarray, notes, band: float = 0.25) -> dict:
    import librosa
    if not notes:
        return {"error": "no notes in score"}
    vm = 69 + 12 * np.log2(f0 / 440.0)                # nan stays nan
    dur_f = max(len(vm), int(notes[-1][1] / HOP_S) + 1)
    vm = np.concatenate([vm, np.full(dur_f - len(vm), np.nan)])
    sc = score_contour(notes, dur_f, HOP_S)
    k = _transposition(vm, sc)
    # global offset (no warp): maximise voiced-both pitch-class agreement over +-3 s
    step = 5
    best_off, best_val = 0, -1.0
    for off in range(-300, 301, step):
        s2 = np.roll(sc, off)
        both = ~np.isnan(s2) & ~np.isnan(vm)
        if both.sum() < 50:
            continue
        d = np.abs(((vm[both] - s2[both] - k) + 6) % 12 - 6)
        val = np.mean(d < 0.5) * both.sum() / max((~np.isnan(s2)).sum(), 1)
        if val > best_val:
            best_val, best_off = val, off
    # DTW on 50 ms frames
    D = 5
    vs, ss = vm[::D], sc[::D]
    C = dtw_cost(ss + k, vs)
    _, wp = librosa.sequence.dtw(C=C, global_constraints=True, band_rad=band)
    wp = wp[::-1]
    # map each score frame (50 ms) to the median aligned vocal frame
    rows: dict[int, list[int]] = {}
    for si, vi in wp:
        rows.setdefault(int(si), []).append(int(vi))
    acc_raw, acc_tr, acc_ch, voiced, n = 0, 0, 0, 0, 0
    for si, vis in rows.items():
        sp = ss[si]
        if np.isnan(sp):
            continue
        n += 1
        vp = vs[vis]
        vp = vp[~np.isnan(vp)]
        if not len(vp):
            continue
        voiced += 1
        d = float(np.median(vp)) - sp
        acc_raw += abs(d) < 0.5
        acc_tr += abs(d - k) < 0.5
        acc_ch += abs(((d + 6) % 12) - 6) < 0.5
    path_slope = np.diff(wp[:, 1]) - np.diff(wp[:, 0]) if len(wp) > 1 else np.zeros(1)
    ref_on = np.array([a_ for a_, _, _ in notes])
    est_on = _onsets_from_f0(vm, HOP_S) - best_off * HOP_S
    return {"transpose_st": int(k), "global_offset_s": round(best_off * HOP_S, 2),
            "pitch_acc_50c": round(acc_raw / max(n, 1), 3), "pitch_acc_50c_transp": round(acc_tr / max(n, 1), 3),
            "chroma_acc_50c": round(acc_ch / max(n, 1), 3), "voicing_recall": round(voiced / max(n, 1), 3),
            "onset_f1_100ms": round(_f1(ref_on, est_on), 3),
            "dtw_off_diagonal_share": round(float(np.mean(path_slope != 0)), 3),
            "score_notes": len(notes), "score_frames": n}
