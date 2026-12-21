"""CPU render probe: run DiffSinger ONNX parts directly (no OpenUtau) to test Frankenstein combos and
speaker-embed travelling. Private, non-commercial research only (see the architecture doc for licences).

One fixed Russian phrase "мама мыла раму" with hand-set phoneme durations and a hand-made f0 line
(glides + light vibrato), so all arms share identical score input. Phoneme names are mapped per bank.

Usage: python -I render_probe.py <out_dir>
Needs onnxruntime, numpy, soundfile. Runs single-threaded on CPU.
"""
import sys, json, pathlib, numpy as np, onnxruntime as ort, soundfile as sf

OUT = pathlib.Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
S = pathlib.Path("/home/newub/w/openutau/xdg-data-cand/OpenUtau/Singers")
C = pathlib.Path("/home/newub/w/openutau/xdg-data/OpenUtau/Singers/Chiaki")
FRAME = 512 / 44100
SO = ort.SessionOptions(); SO.intra_op_num_threads = 2; SO.inter_op_num_threads = 1

BANKS = {
    "awata": dict(root=S / "Awata_Weak_DS_v3", acoustic="dsmain/acoustic.onnx", phonemes="dsmain/phonemes.json",
                  languages="dsmain/languages.json", vocoder="dsvocoder/pc_nsf_hifigan_44.1k_hop512_128bin_2025.02.onnx",
                  embeds="embeds", max_depth=0.6),
    "oktyabrina": dict(root=S / "Oktyabrina_DS_v1.1", acoustic="onnx/acoustic.onnx", phonemes="lang/phonemes.json",
                       languages="lang/languages.json", vocoder="dsvocoder/pc_tgm_hifigan_100.onnx", embeds="embeds",
                       max_depth=0.6, var_ling="dsvariance/onnx/linguistic.onnx", var="dsvariance/onnx/variance.onnx"),
    "chiaki": dict(root=C, acoustic="files/acoustic.onnx", phonemes="files/phonemes.json",
                   languages="files/languages.json", vocoder="dsvocoder/chiaki_vocoder_2026.12.1.onnx", embeds="embeds",
                   max_depth=0.3, var_ling="files/linguistic-variance.onnx", var="files/variance.onnx",
                   var_phonemes="files/phonemes-variance.json"),
}
# "мама мыла раму": (phoneme, frames). hhskt-style names (Awata/Oktyabrina); CHiAKi map below.
PHRASE = [("SP", 20), ("m", 7), ("a", 32), ("m", 7), ("a", 32), ("m", 7), ("y", 32), ("l", 7), ("a", 32),
          ("r", 6), ("a", 32), ("m", 7), ("u", 60), ("SP", 20)]
CHIAKI_MAP = {"y": "Y"}
NOTES = [None, 64, 64, 64, 64, 67, 67, 65, 65, 64, 64, 62, 62, None]  # midi per phone (rests reuse neighbour)

_sess = {}
def sess(p):
    p = str(p)
    if p not in _sess: _sess[p] = ort.InferenceSession(p, SO, providers=["CPUExecutionProvider"])
    return _sess[p]

def emb(bank, name):
    b = BANKS[bank]; return np.fromfile(b["root"] / b["embeds"] / f"{name}.emb", dtype="<f4")

def tokens_for(bank, key="phonemes"):
    b = BANKS[bank]; ph = json.load(open(b["root"] / b.get(key, b["phonemes"])))
    lang = json.load(open(b["root"] / b["languages"]))["ru"]
    toks, langs = [], []
    for p, _ in PHRASE:
        if p in ("SP", "AP"): toks.append(ph[p]); langs.append(0); continue
        q = CHIAKI_MAP.get(p, p) if bank == "chiaki" else p
        toks.append(ph[f"ru/{q}"]); langs.append(lang)
    return np.array([toks], np.int64), np.array([langs], np.int64)

def midi_curve():
    """Frame-level MIDI line: notes with 60 ms glides and 5.5 Hz +-25 cent vibrato on the last vowel."""
    durs = [d for _, d in PHRASE]; n = sum(durs)
    filled = list(NOTES); filled[0] = NOTES[1]; filled[-1] = NOTES[-2]
    m = np.concatenate([np.full(d, float(x)) for d, x in zip(durs, filled)])
    k = max(1, int(0.06 / FRAME)); m = np.convolve(np.pad(m, (k, k), mode="edge"), np.ones(2 * k + 1) / (2 * k + 1), "same")[k:-k]
    start = sum(durs[:-2]); t = np.arange(durs[-2]) * FRAME
    ramp = np.clip(t / 0.25, 0, 1)
    m[start:start + durs[-2]] += 0.25 * ramp * np.sin(2 * np.pi * 5.5 * t)
    return m

def variance(bank, spk, pitch_midi):
    """Run a bank's own variance model; returns dict of predicted curves (tension/voicing/breathiness)."""
    b = BANKS[bank]
    toks, langs = tokens_for(bank, "var_phonemes")
    ph_dur = np.array([[d for _, d in PHRASE]], np.int64); n = int(ph_dur.sum())
    ling = sess(b["root"] / b["var_ling"])
    enc, _ = ling.run(None, {"tokens": toks, "languages": langs, "ph_dur": ph_dur})
    v = sess(b["root"] / b["var"]); names = [i.name for i in v.get_inputs()]
    feed = {"encoder_out": enc, "ph_dur": ph_dur, "pitch": pitch_midi[None].astype(np.float32),
            "spk_embed": np.repeat(spk[None, None], n, 1).astype(np.float32), "steps": np.array(20, np.int64)}
    nvar = [x for x in ("energy", "breathiness", "voicing", "tension") if x in names]
    for x in nvar: feed[x] = np.zeros((1, n), np.float32)
    feed["retake"] = np.ones((1, n, len(nvar)), bool)
    outs = v.run(None, feed)
    return {o.name.replace("_pred", ""): r[0] for o, r in zip(v.get_outputs(), outs)}

def acoustic(bank, spk_frames, f0, curves=None, depth=None, steps=20, gender=0.0):
    b = BANKS[bank]; a = sess(b["root"] / b["acoustic"]); names = [i.name for i in a.get_inputs()]
    toks, langs = tokens_for(bank); n = len(f0)
    feed = {"tokens": toks, "languages": langs, "durations": np.array([[d for _, d in PHRASE]], np.int64),
            "f0": f0[None].astype(np.float32), "spk_embed": spk_frames[None].astype(np.float32),
            "depth": np.array(b["max_depth"] if depth is None else depth, np.float32), "steps": np.array(steps, np.int64)}
    if "gender" in names: feed["gender"] = np.full((1, n), gender, np.float32)
    if "velocity" in names: feed["velocity"] = np.ones((1, n), np.float32)
    for x in ("energy", "breathiness", "voicing", "tension"):
        if x in names:
            feed[x] = (curves or {}).get(x, np.full(n, {"tension": 0.0}.get(x, -40.0)))[None].astype(np.float32)
    return a.run(None, feed)[0]

def vocode(vbank, mel, f0):
    b = BANKS[vbank]; v = sess(b["root"] / b["vocoder"])
    wav = v.run(None, {"mel": mel.astype(np.float32), "f0": f0[None].astype(np.float32)})[0]
    return np.asarray(wav).reshape(-1)

def save(name, wav, meta):
    wav = wav / max(1e-6, np.abs(wav).max()) * 0.89
    sf.write(OUT / f"{name}.wav", wav, 44100)
    with open(OUT / "renders.jsonl", "a") as f: f.write(json.dumps({"clip": name, **meta}) + "\n")
    print("wrote", name, meta, flush=True)

def frames(vec, n): return np.repeat(vec[None], n, 0)

def path_embeds(waypoints, n):
    """Piecewise-linear travel through a list of (embed) waypoints across n frames (OpenUtau-style frame mix)."""
    segs = len(waypoints) - 1; out = np.zeros((n, waypoints[0].shape[0]), np.float32)
    for i in range(n):
        x = i / max(1, n - 1) * segs; k = min(int(x), segs - 1); w = x - k
        out[i] = (1 - w) * waypoints[k] + w * waypoints[k + 1]
    return out

if __name__ == "__main__":
    midi = midi_curve(); f0 = 440.0 * 2 ** ((midi - 69) / 12); n = len(f0)
    only = set(sys.argv[2].split(",")) if len(sys.argv) > 2 else None
    A = {k: emb("awata", k) for k in ["1_original", "4_vivid", "5_mature", "2_soft", "6_dark", "7_cute"]}
    O = emb("oktyabrina", "mos01normal_oktyabrina"); CH = emb("chiaki", "chiaki")
    okt_var = variance("oktyabrina", O, midi)
    ch_var = variance("chiaki", CH, midi)
    np.savez(OUT / "variance_curves.npz", **{f"okt_{k}": v for k, v in okt_var.items()}, **{f"chiaki_{k}": v for k, v in ch_var.items()})
    print("okt variance", {k: (round(float(v.min()), 2), round(float(v.max()), 2)) for k, v in okt_var.items()})
    print("chiaki variance", {k: (round(float(v.min()), 2), round(float(v.max()), 2)) for k, v in ch_var.items()})
    jobs = {
        # natives
        "c01": ("awata native (1_original, own vocoder)", lambda: vocode("awata", acoustic("awata", frames(A["1_original"], n), f0), f0)),
        "c02": ("oktyabrina native (own variance curves, own vocoder)", lambda: vocode("oktyabrina", acoustic("oktyabrina", frames(O, n), f0, okt_var), f0)),
        "c03": ("chiaki native (own variance curves, own vocoder)", lambda: vocode("chiaki", acoustic("chiaki", frames(CH, n), f0, ch_var), f0)),
        # vocoder swaps
        "c04": ("awata acoustic + chiaki vocoder (Apache-2.0)", lambda: vocode("chiaki", acoustic("awata", frames(A["1_original"], n), f0), f0)),
        "c05": ("oktyabrina acoustic + awata vocoder (openvpi pc-nsf)", lambda: vocode("awata", acoustic("oktyabrina", frames(O, n), f0, okt_var), f0)),
        "c06": ("oktyabrina acoustic + chiaki vocoder", lambda: vocode("chiaki", acoustic("oktyabrina", frames(O, n), f0, okt_var), f0)),
        # variance-curve swap: chiaki's predicted tension drives oktyabrina (voicing from oktyabrina)
        "c07": ("oktyabrina acoustic, tension from chiaki variance model", lambda: vocode("oktyabrina", acoustic("oktyabrina", frames(O, n), f0, {"voicing": okt_var["voicing"], "tension": ch_var["tension"]}), f0)),
        # foreign embeds
        "c08": ("awata acoustic with oktyabrina's embed (foreign space)", lambda: vocode("awata", acoustic("awata", frames(O * (np.linalg.norm(A["1_original"]) / np.linalg.norm(O)), n), f0), f0)),
        "c09": ("awata acoustic with zero embed", lambda: vocode("awata", acoustic("awata", frames(np.zeros_like(O), n), f0), f0)),
        # travelling inside awata
        "t01": ("awata travel 1_original -> 4_vivid -> 5_mature (linear, per frame)", lambda: vocode("awata", acoustic("awata", path_embeds([A["1_original"], A["4_vivid"], A["5_mature"]], n), f0), f0)),
        "t02": ("awata 4_vivid static", lambda: vocode("awata", acoustic("awata", frames(A["4_vivid"], n), f0), f0)),
        "t03": ("awata 5_mature static", lambda: vocode("awata", acoustic("awata", frames(A["5_mature"], n), f0), f0)),
        "t04": ("awata extrapolated 2*vivid - original (beyond endpoint)", lambda: vocode("awata", acoustic("awata", frames(2 * A["4_vivid"] - A["1_original"], n), f0), f0)),
        "t05": ("awata extrapolated 3*vivid - 2*original", lambda: vocode("awata", acoustic("awata", frames(3 * A["4_vivid"] - 2 * A["1_original"], n), f0), f0)),
        "t06": ("awata travel original -> extrapolated 3*vivid-2*original (straight line past endpoint)", lambda: vocode("awata", acoustic("awata", path_embeds([A["1_original"], 3 * A["4_vivid"] - 2 * A["1_original"]], n), f0), f0)),
        "t07": ("awata travel 7_cute -> 6_dark", lambda: vocode("awata", acoustic("awata", path_embeds([A["7_cute"], A["6_dark"]], n), f0), f0)),
        "t08": ("awata midpoint 0.5*(1_original+5_mature) static", lambda: vocode("awata", acoustic("awata", frames(0.5 * (A["1_original"] + A["5_mature"]), n), f0), f0)),
    }
    for k, (desc, fn) in jobs.items():
        if only and k not in only: continue
        save(k, fn(), {"desc": desc, "frames": n})
