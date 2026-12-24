"""The guide singer's real tensors around «флешки», for the number guide. OpenUtau keeps every network's output in its cache; we read the ones of our render, rebuild the inputs,
and run the same networks once more (CPU, own noise) to look at the steps in between.
  /home/newub/w/ComfyUI/.venv/bin/python scripts/number_guide/trace_singer.py OUT.npz      also writes OUT.json (quoted numbers)"""
import datetime, json, os, struct, sys
from pathlib import Path
import numpy as np, onnxruntime as ort, scipy.io.wavfile as W
R = Path(__file__).resolve().parents[2]; B = R / "exp_output/pipeline_runs/2026-12-23-jazz/builds/jazz_ru_v6_chiA/openutau"; CACHE = Path("/home/newub/w/openutau/xdg-cache/OpenUtau"); S = Path("/home/newub/w/openutau/xdg-data-cand/OpenUtau/Singers/Chiaki")
FR = 512 / 44100 * 1000; out = Path(sys.argv[1])
def rstr(f):
    n = s = 0
    while True:
        b = f.read(1)[0]; n |= (b & 127) << s; s += 7
        if b < 128: return f.read(n).decode()
def tc(p):                                                    # OpenUtau's cache file: name, type, shape, data
    f = open(p, "rb"); assert rstr(f) == "TENSORCACHE"; o = {}
    for _ in range(struct.unpack("<i", f.read(4))[0]):
        nm = rstr(f); t, r = struct.unpack("<ii", f.read(8)); sh = struct.unpack(f"<{r}i", f.read(4 * r)); n = struct.unpack("<i", f.read(4))[0]; d = np.dtype({1: np.float32, 7: np.int64, 9: np.bool_}[t]); o[nm] = np.frombuffer(f.read(n * d.itemsize), d).reshape(sh)
    return o
notes = json.load(open(B / "vocal_vib.phonemes.json"))["notes"]; ph = []
for n in notes:
    for x in n["phonemes"]:
        ph.append((x["Phoneme"], x["PositionMs"], x["DurationMs"]))
k = 0                                                         # the first phrase: phonemes that follow each other without a gap, from the first breath
phr = [ph[0]]
for a in ph[1:]:
    if a[1] - (phr[-1][1] + phr[-1][2]) > .5: break
    phr.append(a)
t0 = phr[0][1] - 8 * FR; segs = [("SP", 8 * FR)] + [(p, d) for p, _, d in phr] + [("SP", 8 * FR)]
acc, prev, dur = 0., 0, []
for _, d in segs: acc += d; f = int(np.round(acc / FR + .5)); dur.append(f - prev); prev = f
total = sum(dur); sess = lambda p: ort.InferenceSession(str(S / p), providers=["CPUExecutionProvider"])
t_log = (datetime.datetime(2026, 12, 23, 14, 54, 0).timestamp(), datetime.datetime(2026, 12, 23, 14, 55, 30).timestamp())   # the vibrato render's log
C = [(os.path.getmtime(p), tc(p)) for p in CACHE.glob("*.tensorcache") if t_log[0] <= os.path.getmtime(p) <= t_log[1]]
# several phrases have the same length: take the sound that matches the recording, then the networks that ran just before it
dry_sr, dry = W.read(B.parent / "audio/vocal_dry.wav"); dry = (dry if dry.ndim == 1 else dry[:, 0]).astype(float); C.sort(key=lambda x: x[0]); ix = int(t0 / 1000 * dry_sr); best = None
for i, (_, c) in enumerate(C):
    if "waveform" in c:
        w = c["waveform"][0]; a = max(0, ix - 3000); d = dry[a:a + len(w) + 6000]; n = 2 ** 20; x = np.fft.irfft(np.fft.rfft(d, n) * np.conj(np.fft.rfft(w, n)), n)[:6000]; k = int(np.abs(x).argmax()); e = d[k:k + len(w)]
        r = abs(np.corrcoef(e, w[:len(e)])[0, 1]) if len(e) > 1000 else 0
        if best is None or r > best[0]: best = (r, i, a + k, len(w))
print("dry stem match: corr", best[0], "start s", best[2] / dry_sr, "expected", t0 / 1000, "frames", best[3] / 512, "ours", total); DRY = best
wav = C[best[1]][1]["waveform"][0]; before = [c for _, c in C[:best[1]]][::-1]; mel = next(c["mel"][0] for c in before if "mel" in c); var = next(c for c in before if "tension_pred" in c); assert len(mel) == total == len(var["tension_pred"][0]) == len(wav) // 512
# ---- the pitch line, rebuilt from the project file: note + 40 ms glide around the change + model's deviation (PITD) + our vibrato
import yaml
U = yaml.safe_load(open(B / "vocal_vib.ustx")); part = (U.get("voice_parts") or U["parts"])[0]; N = part["notes"]; ms = lambda tick: tick * 60000 / 132.000132 / 480; off = part.get("position", 0)
cv = next(c for c in part["curves"] if c["abbr"] == "pitd"); tt = np.arange(total) * FR + t0
base = np.zeros(total); vib = np.zeros(total); last = N[0]["tone"]
for i, n in enumerate(N):
    s, e = ms(n["position"] + off), ms(n["position"] + n["duration"] + off); m = tt >= s; base[m] = n["tone"]
if tt[0] < ms(N[0]["position"] + off): base[tt < ms(N[0]["position"] + off)] = N[0]["tone"]
for a, n in zip(N, N[1:]):                                    # glide: sine ease from -40 to +40 ms around each note start
    s = ms(n["position"] + off); gap = s - ms(a["position"] + a["duration"] + off); m = (tt >= s - 40) & (tt <= s + 40); u = (tt[m] - s + 40) / 80
    if gap < 1: base[m] = a["tone"] + (n["tone"] - a["tone"]) * (1 - np.cos(np.pi * u)) / 2
for n in N:
    v = n["vibrato"]; s, L = ms(n["position"] + off), ms(n["duration"])
    if v["length"] <= 0: continue
    st = 1 - v["length"] / 100; m = (tt >= s + st * L) & (tt < s + L); x = (tt[m] - s) / L; pos = x - st; ln = v["length"] / 100
    fade = np.minimum(1, np.minimum(pos / (ln * v["in"] / 100), (1 - x) / (ln * v["out"] / 100))); vib[m] = np.sin(2 * np.pi * (pos * L / v["period"] + v["shift"] / 100)) * v["depth"] / 100 * fade
pitd = np.interp(tt, [ms(x + off) for x in cv["xs"]], cv["ys"]) / 100
midi = base + pitd + vib; f0 = 440 * 2 ** ((midi - 69) / 12)
voc = sess("dsvocoder/chiaki_vocoder_2026.12.1.onnx"); w2 = voc.run(None, {"mel": mel[None], "f0": f0[None].astype(np.float32)})[0].reshape(-1); print("vocoder check: corr with the cached sound", np.corrcoef(w2, wav)[0, 1])
# ---- the networks again, own noise
sv = lambda f, **k: {i.name: k[i.name] for i in f.get_inputs()}
pj = json.load(open(S / "files/phonemes.json")); lj = json.load(open(S / "files/languages.json")); spk = np.fromfile(S / "embeds/chiaki.emb", "<f4"); names = [p for p, _ in segs]
tok = np.array([[pj[p] for p in names]]); lang = np.array([[lj[p.split("/")[0]] if "/" in p else 0 for p in names]]); D = np.array([dur]); one = np.ones((1, total), np.float32)
ac = sess("files/acoustic.onnx"); feed = dict(tokens=tok, languages=lang, durations=D, f0=f0[None].astype(np.float32), tension=var["tension_pred"], breathiness=var["breathiness_pred"], gender=0 * one, velocity=one, spk_embed=np.repeat(spk[None, None], total, 1))
run = lambda depth, steps: ac.run(None, dict(feed, depth=np.array(depth, np.float32), steps=np.array(steps, np.int64)))[0][0]
aux = run(0., 20); st = {k: run(.3, k) for k in (1, 2, 5, 20)}; again = run(.3, 20)
import onnx, onnx.numpy_helper as nh                          # how the pitch enters: one number -> 384
G = onnx.load(str(S / "files/acoustic.onnx")); ini = {x.name: x for x in G.graph.initializer}; nd = next(n for n in G.graph.node if n.name == "/fs2/pitch_embed/MatMul"); PW = nh.to_array(ini[nd.input[1]]).reshape(-1); PB = nh.to_array(ini["fs2.pitch_embed.bias"])
span = [i for i, p in enumerate(names) if p == "ru/l" and names[i - 1] == "ru/f" and names[i + 1] == "ru/e"][0]; cs = np.cumsum([0] + dur); w0, w1 = int(cs[span - 1]), int(cs[span + 5]); mid = int((cs[span + 1] + cs[span + 2]) // 2)
rms = lambda a, b: float(np.sqrt(((a - b) ** 2).mean()))
J = {"segs": names, "dur_frames": dur, "t0_ms": t0, "phonemes": phr, "word_frames": [w0, w1], "word_segs": names[span - 1:span + 5], "word_seg_frames": dur[span - 1:span + 5], "token_ids": tok[0, span - 1:span + 5].tolist(), "mid_frame": mid,
     "mid_pitch": {"note": float(base[mid]), "model_deviation_st": float(pitd[mid]), "vibrato_st": float(vib[mid]), "midi": float(midi[mid]), "hz": float(f0[mid])}, "dry_stem_corr": float(DRY[0]), "vocoder_corr": float(np.corrcoef(w2, wav)[0, 1]),
     "pitch_embed": {"x": float(np.log(1 + f0[mid] / 700)), "w": PW[:4].tolist(), "b": PB[:4].tolist(), "out": (PW * np.log(1 + f0[mid] / 700) + PB)[:4].tolist()}, "speaker": spk[:4].tolist(), "mel_mid": mel[mid, :8].tolist(),
     "tension_mid": float(var["tension_pred"][0, mid]), "breath_mid": float(var["breathiness_pred"][0, mid]), "mel_rms_to_cached": {"rough": rms(aux, mel), **{str(k): rms(v, mel) for k, v in st.items()}, "same settings, other noise": rms(again, st[20])}, "word_rms": {"rough": rms(aux[w0:w1], mel[w0:w1]), "20": rms(st[20][w0:w1], mel[w0:w1])},
     "samples_mid": wav[mid * 512:mid * 512 + 8].tolist(), "notes": [[n["position"], n["duration"], n["tone"], n["lyric"], n["vibrato"]] for n in N[7:9]]}
np.savez(out, mel=mel, wav=wav, tension=var["tension_pred"][0], breath=var["breathiness_pred"][0], dur=np.array(dur), t0=t0, midi=midi, base=base, pitd=pitd, vib=vib, aux=aux, **{f"st{k}": v for k, v in st.items()})
json.dump(J, open(out.with_suffix(".json"), "w"), ensure_ascii=False, indent=1); print(json.dumps({k: v for k, v in J.items() if k not in ("phonemes", "segs", "dur_frames")}, ensure_ascii=False))
