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
  (v1.3: steps 2-4 changed after the code review; melody()'s docstring is authoritative.)
  4. onset F1 (100 ms) between score onsets and vocal note onsets (f0 segmentation) after only a global time
     offset (no warp), so warping cannot manufacture it; plus the DTW path's local tempo spread.
"""
from __future__ import annotations

import contextlib

import numpy as np

HOP_S = 0.01
MIN_NOTE_FRAMES = 5       # a note is readable with at least this many voiced 10 ms frames
VOICED_P = 0.5


@contextlib.contextmanager
def no_dither():
    """torchcrepe adds random noise (up to 20 cents) to every pitch, to hide its 20-cent steps. Without it the same
    file always gives the same numbers, and a value is at most 10 cents off instead of 30."""
    from torchcrepe import convert
    old = convert.dither
    convert.dither = lambda cents: cents
    try:
        yield
    finally:
        convert.dither = old


def f0_track(vocal: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """(f0_hz with nan when unvoiced, periodicity) at HOP_S."""
    import librosa
    y16 = librosa.resample(vocal, orig_sr=sr, target_sr=16000).astype(np.float32)
    try:
        import torch
        import torchcrepe
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        x = torch.from_numpy(y16)[None]
        with no_dither():
            f0, per = torchcrepe.predict(x, 16000, hop_length=160, fmin=65.0, fmax=1100.0, model="full",
                                         decoder=torchcrepe.decode.viterbi, return_periodicity=True, batch_size=256,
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
    """Semitone shift k (-24..+24) maximising the overlap of duration-weighted pitch histograms. Bins are centred
    on integer MIDI pitches (edges at .5): with integer edges a vocal 2 cents flat fell into the bin below
    (review finding 1)."""
    bins = np.arange(9.5, 131.5)
    hv = np.histogram(vm[~np.isnan(vm)], bins=bins)[0].astype(float)
    hs = np.histogram(sc[~np.isnan(sc)], bins=bins)[0].astype(float)
    if hv.sum() == 0 or hs.sum() == 0:
        return 0
    hv /= hv.sum(); hs /= hs.sum()
    best, bk = -1.0, 0
    for k in range(-24, 25):
        o = np.minimum(hv, np.roll(hs, k)).sum()
        if o > best + 1e-9 or (abs(o - best) < 1e-9 and abs(k) < abs(bk)):
            best, bk = o, k
    return bk


def _onsets_from_f0(vm: np.ndarray, hop: float) -> np.ndarray:
    """Note onsets from an f0 contour (MIDI, nan = unvoiced): voicing starts, and pitch steps > 0.7 semitone
    against the median of the previous 60 ms that hold for 50 ms. Comparing with a running median, not the
    previous frame, catches legato note changes made of small glide steps (review finding 8)."""
    look, hold = max(1, int(0.06 / hop)), max(1, int(0.05 / hop))
    on, run_start = [], None
    last_on = -10 ** 9
    for i, m in enumerate(vm):
        if np.isnan(m):
            run_start = None
            continue
        if run_start is None:
            run_start = i
            on.append(i); last_on = i
            continue
        lo = max(run_start, last_on, i - look)
        if i - lo < 2:
            continue
        ref = np.nanmedian(vm[lo:i])
        seg = vm[i:i + hold]
        if abs(m - ref) > 0.7 and len(seg) and np.nanmedian(np.abs(seg - ref)) > 0.7:
            on.append(i); last_on = i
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


def _frame_acc(vm: np.ndarray, sc: np.ndarray, k: int) -> dict:
    """Frame-wise agreement on the score's note frames (vocal and score already aligned frame to frame)."""
    note = ~np.isnan(sc)
    n = int(note.sum())
    voiced = note & ~np.isnan(vm)
    d = vm[voiced] - sc[voiced]
    return {"pitch_acc_50c": round(float(np.sum(np.abs(d) < 0.5)) / max(n, 1), 3),
            "pitch_acc_50c_transp": round(float(np.sum(np.abs(d - k) < 0.5)) / max(n, 1), 3),
            "chroma_acc_50c": round(float(np.sum(np.abs((d + 6) % 12 - 6) < 0.5)) / max(n, 1), 3),
            "voicing_recall": round(float(voiced.sum()) / max(n, 1), 3)}


def _dtw_acc(vm: np.ndarray, sc: np.ndarray, k: int, band: float) -> tuple[float, float]:
    """Transposition-removed accuracy after DTW on 50 ms frames; returns (accuracy, share of off-diagonal steps)."""
    import librosa
    D = 5
    vs, ss = vm[::D], sc[::D]
    _, wp = librosa.sequence.dtw(C=dtw_cost(ss + k, vs), global_constraints=True, band_rad=band)
    wp = wp[::-1]
    rows: dict[int, list[int]] = {}
    for si, vi in wp:
        rows.setdefault(int(si), []).append(int(vi))
    hit = n = 0
    for si, vis in rows.items():
        if np.isnan(ss[si]):
            continue
        n += 1
        vp = vs[vis]
        vp = vp[~np.isnan(vp)]
        if len(vp) and abs(float(np.median(vp)) - ss[si] - k) < 0.5:
            hit += 1
    slope = np.diff(wp[:, 1]) - np.diff(wp[:, 0]) if len(wp) > 1 else np.zeros(1)
    return hit / max(n, 1), float(np.mean(slope != 0))


def note_hits(vm: np.ndarray, notes, off_s: float, k: float) -> tuple[float, float]:
    """(share of the readable notes whose middle sung pitch is within half a semitone of note + k, share of notes that
    are readable). Consonants, gaps and slides at the start of a note do not count against the singer."""
    right = readable = 0
    for a, b, p in notes:
        x = vm[max(0, int(round((a + off_s) / HOP_S))):max(0, int(round((b + off_s) / HOP_S)))]
        x = x[~np.isnan(x)]
        if len(x) >= MIN_NOTE_FRAMES:
            readable += 1
            right += abs(float(np.median(x)) - p - k) < 0.5
    return right / max(readable, 1), readable / max(len(notes), 1)


def melody(f0: np.ndarray, notes, band: float = 0.25, shuffles: int = 3, seed: int = 0) -> dict:
    """See the module docstring. notes_right / notes_readable: note_hits (since 1.5). Two alignments:
    - global offset only (no warp, +-5 s): pitch_acc_50c, pitch_acc_50c_transp, chroma_acc_50c, voicing_recall,
      onset_f1_100ms. Warping cannot inflate these; a take sung at another tempo scores low here.
    - DTW: dtw_acc_transp, and dtw_chance_transp = the same DTW against the score's own notes in shuffled order
      (mean of `shuffles`), because DTW can make a wrong tune look right (review finding 2: shuffled notes reached
      0.50-0.70). dtw_excess = dtw_acc_transp - dtw_chance_transp; dtw_kappa = dtw_excess / (1 - chance) is the tempo-robust
      fidelity number (1 = perfect, 0 = no better than the right notes in random order). Chance is high for
      melodies built from few pitches (0.67 for a 5-pitch test tune), hence the normalisation."""
    if not notes:
        return {"error": "no notes in score"}
    vm = 69 + 12 * np.log2(f0 / 440.0)                # nan stays nan
    dur_f = max(len(vm), int(notes[-1][1] / HOP_S) + 1)
    vm = np.concatenate([vm, np.full(dur_f - len(vm), np.nan)])
    sc = score_contour(notes, dur_f, HOP_S)
    k = _transposition(vm, sc)
    best_off, best_val = 0, -1.0
    for off in range(-500, 501, 5):
        s2 = np.roll(sc, off)
        if off > 0:
            s2[:off] = np.nan
        elif off < 0:
            s2[off:] = np.nan
        both = ~np.isnan(s2) & ~np.isnan(vm)
        if both.sum() < 50:
            continue
        d = np.abs(((vm[both] - s2[both] - k) + 6) % 12 - 6)
        val = np.sum(d < 0.5) / max((~np.isnan(s2)).sum(), 1)
        if val > best_val:
            best_val, best_off = val, off
    s_al = np.roll(sc, best_off)
    if best_off > 0:
        s_al[:best_off] = np.nan
    elif best_off < 0:
        s_al[best_off:] = np.nan
    out = {"transpose_st": int(k), "global_offset_s": round(best_off * HOP_S, 2), **_frame_acc(vm, s_al, k)}
    ref_on = np.array([a_ for a_, _, _ in notes])
    out["onset_f1_100ms"] = round(_f1(ref_on, _onsets_from_f0(vm, HOP_S) - best_off * HOP_S), 3)
    acc, offd = _dtw_acc(vm, sc, k, band)
    rng = np.random.default_rng(seed)
    pitches = np.array([p for _, _, p in notes])
    right, readable = note_hits(vm, notes, best_off * HOP_S, k)
    rng_notes = np.random.default_rng(seed)           # its own draw: the shuffles for kappa stay as in 1.4
    luck = [note_hits(vm, [(a_, b_, int(q)) for (a_, b_, _), q in zip(notes, rng_notes.permutation(pitches))],
                      best_off * HOP_S, k)[0] for _ in range(20)]
    out.update(notes_right=round(right, 3), notes_readable=round(readable, 3), notes_right_shuffled=round(float(np.mean(luck)), 3))
    chance = [_dtw_acc(vm, score_contour([(a_, b_, int(q)) for (a_, b_, _), q in zip(notes, rng.permutation(pitches))],
                                        dur_f, HOP_S), k, band)[0] for _ in range(shuffles)]
    ch = float(np.mean(chance))
    out.update(dtw_acc_transp=round(acc, 3), dtw_chance_transp=round(ch, 3),
               dtw_excess=round(acc - ch, 3), dtw_kappa=round((acc - ch) / max(1e-6, 1 - ch), 3), dtw_off_diagonal_share=round(offd, 3),
               score_notes=len(notes))
    return out
