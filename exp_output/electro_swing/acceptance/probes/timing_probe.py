"""Timing probe for the electro-swing acceptance run: swing ratio and push landing, on guides and ACE takes.

Swing ratio. The beat grid comes from librosa's beat tracker on the full mix (start 122 bpm). For each beat interval,
the strongest onset-strength peak at beat phase 0.3-0.8 (if it rises above the interval's median by PEAK_K x the
take's median absolute deviation) is an off-beat eighth at phase p; ratio = p / (1 - p) (straight 1.0, triplet
swing 2.0). Reported per signal: mix, separated accompaniment, separated vocal (the harness's cached separation),
as the median over found eighths, with the count. A histogram-free median per signal keeps one loud fill from
deciding.

Push landing. The pushed syllables and their felt beats come from probes/out/push_landing_<draft>.json (build
timeline), shifted to the guide timeline by the guide's shift_s (and warped with the same swing map when the guide
was retimed, --swing). The take's vocal onset envelope is aligned to the guide's vocal onset envelope by one global
lag (cross-correlation within +-0.5 s). For each push, the strongest vocal onset in [push - 120 ms, beat + 100 ms] is
its landing; it is kept as a push when it lands within 80 ms of the push onset (and "on beat" within 80 ms of the
beat; anything else is neither). Only pushes with no other
score onset in that window are used. Control: on-beat syllables on beat 1 or 3 between the first and last push with
no other score onset in the same-shaped window; a control read as "pushed" is a false push. push_kept = kept /
usable pushes; control_false = false pushes / controls.

A score-swung guide (build tempo.json has "swing") has swung score MIDI times; they are mapped back to straight
before the usable-window checks (push times are straight and warped per row by the label's ratio).

Usage (harness env, scripts/music_eval/uvrun.sh): python timing_probe.py OUT.json DRAFT GUIDE_JSON label=AUDIO[=swing] ...
  the label's audio is a take (or a guide); "=1.5" after the audio warps the push/beat times by that swing ratio.
"""
import json
import sys
from pathlib import Path

import librosa
import mido
import numpy as np

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
from scripts.music_eval.audio import SR, load, separate  # noqa: E402

A = REPO / "exp_output/electro_swing/acceptance"
HOP = 256
FPS = SR / HOP
PEAK_K = 2.0
TOL = 0.08       # a landing within 80 ms of the push onset counts as pushed, within 80 ms of the beat as on the beat


def midi_onsets(path):
    mf = mido.MidiFile(path)
    out, t, tempo = [], 0.0, 500000
    for m in mido.merge_tracks(mf.tracks):
        if m.time:
            t += mido.tick2second(m.time, mf.ticks_per_beat, tempo)
        if m.type == "set_tempo":
            tempo = m.tempo
        elif m.type == "note_on" and m.velocity > 0:
            out.append(t)
    return np.array(sorted(out))


def warp_fn(bpm, r):
    beat = 60.0 / bpm
    first = r / (1 + r)

    def w(t):
        t = np.asarray(t, dtype=float)
        k, p = np.floor(t / beat), (t / beat) % 1.0
        return (k + np.where(p < 0.5, p * 2 * first, first + (p - 0.5) * 2 * (1 - first))) * beat
    return w


def env(y):
    e = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP)
    return e / (np.max(e) + 1e-9)


def swing(e, beats):
    ph = []
    mad = np.median(np.abs(e - np.median(e))) + 1e-9
    for b0, b1 in zip(beats[:-1], beats[1:]):
        i0, i1 = int(b0 * FPS), int(b1 * FPS)
        if i1 - i0 < 8:
            continue
        seg = e[i0:i1]
        n = len(seg)
        lo, hi = int(0.3 * n), int(0.8 * n)
        j = lo + int(np.argmax(seg[lo:hi]))
        if seg[j] - np.median(seg) > PEAK_K * mad:
            ph.append(j / n)
    if not ph:
        return {"ratio": None, "n": 0}
    p = float(np.median(ph))
    return {"ratio": round(p / (1 - p), 3), "phase": round(p, 3), "n": len(ph),
            "phase_iqr": [round(float(np.percentile(ph, 25)), 3), round(float(np.percentile(ph, 75)), 3)]}


def main():
    out_path, draft, guide_json = sys.argv[1], sys.argv[2], sys.argv[3]
    g = json.loads(Path(guide_json).read_text())
    base = g
    while "base" in base and Path(base["base"]).exists() and "shift_s" not in base:
        base = json.loads(Path(base["base"]).read_text())
    if "retime" in g:
        base = json.loads(Path(g["retime"]["from"]).read_text())
        while "shift_s" not in base:
            base = json.loads(Path(base["base"]).read_text())
    shift = base["shift_s"]
    bpm = g["bpm"]
    pl = json.loads((A / "probes/out" / f"push_landing_{draft}.json").read_text())
    straight_mid = base["score_midi"].replace("_score.mid", "_score_sung.mid")
    ons = midi_onsets(straight_mid)                     # score onsets, guide timeline
    tl = json.loads((Path(base["build"]) / "logs/tempo.json").read_text())
    if "swing" in tl:                                   # a score-swung guide: its MIDI is swung, map back to straight
        r0 = tl["swing"]["ratio"]
        first, beat0 = r0 / (1 + r0), 60.0 / bpm
        k, q = np.floor(ons / beat0), (ons / beat0) % 1.0
        ons = (k + np.where(q < first, q / (2 * first), 0.5 + (q - first) / (2 * (1 - first)))) * beat0
    pushes = [(p["onset_s"] - shift, p["felt_s"] - shift, p["text"]) for p in pl["pushes"]]
    beat = 60.0 / bpm
    lo_t, hi_t = min(p[0] for p in pushes), max(p[1] for p in pushes)
    controls = [t for t in ons if lo_t <= t <= hi_t and abs(t / beat - round(t / beat)) < 1e-3 and round(t / beat) % 2 == 0
                and not any(abs(t - p[1]) < 1e-3 for p in pushes)]
    controls = [(t - beat / 2, t, "ctl") for t in controls]   # same shape: "push" slot an eighth before the beat

    def usable(p0, b):
        w = ons[(ons > p0 - 0.12 + 1e-3) & (ons < b + 0.10)]
        others = [t for t in w if abs(t - p0) > 1e-3 and abs(t - b) > 1e-3]
        return not others

    pushes = [p for p in pushes if usable(p[0], p[1])]
    controls = [c for c in controls if usable(c[0], c[1]) and not np.any(np.abs(ons - c[0]) < 1e-3)]
    gv, _ = separate(g["audio"])
    ge = env(gv)
    res = {}
    for arg in sys.argv[4:]:
        parts = arg.split("=")
        lab, audio = parts[0], parts[1]
        r = float(parts[2]) if len(parts) > 2 else 1.0
        w = warp_fn(bpm, r) if r != 1.0 else (lambda t: np.asarray(t, dtype=float))
        mix = load(audio, SR)
        v, acc = separate(audio)
        tempo, bf = librosa.beat.beat_track(y=mix, sr=SR, hop_length=HOP, start_bpm=bpm, units="frames")
        beats = bf / FPS
        ve = env(v)
        row = {"tempo_bpm": round(float(np.atleast_1d(tempo)[0]), 1), "n_beats": len(beats),
               "swing_mix": swing(env(mix), beats), "swing_accomp": swing(env(acc), beats), "swing_vocal": swing(ve, beats)}
        n = min(len(ve), len(ge))
        lags = range(-int(0.5 * FPS), int(0.5 * FPS) + 1)
        xc = [float(np.dot(ve[max(0, L):n + min(0, L)], ge[max(0, -L):n - max(0, L)])) for L in lags]
        lag = list(lags)[int(np.argmax(xc))] / FPS          # take time = guide time + lag
        row["lag_s"] = round(lag, 3)

        def land(items):
            out = []
            for p0, b, txt in items:
                p0w, bw = float(w(p0)), float(w(b))
                i0, i1 = int((p0w - 0.12 + lag) * FPS), int((bw + 0.10 + lag) * FPS)
                if i1 > len(ve) or i0 < 0:
                    continue
                j = i0 + int(np.argmax(ve[i0:i1]))
                t = j / FPS - lag
                out.append({"text": txt, "push_s": round(p0w, 3), "beat_s": round(bw, 3), "land_s": round(t, 3),
                            "land_vs_beat_ms": round((t - bw) * 1000), "pushed": bool(abs(t - p0w) <= TOL),
                            "on_beat": bool(abs(t - bw) <= TOL)})
            return out
        P, C = land(pushes), land(controls)
        row.update({"pushes": len(P), "push_kept": round(sum(x["pushed"] for x in P) / max(1, len(P)), 3),
                    "push_land_med_ms": int(np.median([x["land_vs_beat_ms"] for x in P])) if P else None,
                    "push_on_beat": round(sum(x["on_beat"] for x in P) / max(1, len(P)), 3),
                    "controls": len(C), "control_false": round(sum(x["pushed"] for x in C) / max(1, len(C)), 3),
                    "control_on_beat": round(sum(x["on_beat"] for x in C) / max(1, len(C)), 3),
                    "push_rows": P, "control_rows": C})
        res[lab] = row
        print(lab, json.dumps({k: v for k, v in row.items() if k != "push_rows"}), flush=True)
    Path(out_path).write_text(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
