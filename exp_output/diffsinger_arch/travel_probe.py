"""Does the timbre travel smoothly? For each vowel window of the travelled clip, project its mean log-mel
spectrum onto the line between the two static endpoint clips (same score, same windows): 0 = start voice,
1 = end voice, >1 = beyond. Also the residual (distance off the line). Embed-space position is the
fraction of the path the window centre lies at.
Usage: python -I travel_probe.py <wav_dir>"""
import sys, pathlib, numpy as np, soundfile as sf
d = pathlib.Path(sys.argv[1]); FR = 512
PH = [20, 7, 32, 7, 32, 7, 32, 7, 32, 6, 32, 7, 60, 20]
starts = np.cumsum([0] + PH)[:-1]
VOW = [2, 4, 6, 8, 10, 12]
def melbank(sr=44100, n=2048, m=80):
    f = np.fft.rfftfreq(n, 1 / sr); mel = lambda x: 2595 * np.log10(1 + x / 700)
    pts = np.interp(np.linspace(mel(60), mel(14000), m + 2), mel(f), f)
    W = np.zeros((m, len(f)))
    for i in range(m):
        l, c, r = pts[i:i + 3]; W[i] = np.clip(np.minimum((f - l) / (c - l), (r - f) / (r - c)), 0, None)
    return W
W = melbank()
def vowel_feats(name):
    x, sr = sf.read(d / f"{name}.wav"); out = []
    for v in VOW:
        a, b = starts[v] * FR + 4 * FR, (starts[v] + PH[v]) * FR - 4 * FR
        seg = x[a:b]; fr = np.lib.stride_tricks.sliding_window_view(seg, 2048)[::256] * np.hanning(2048)
        S = np.abs(np.fft.rfft(fr, axis=1)) ** 2
        lm = np.log(S @ W.T + 1e-8).mean(0); out.append(lm - lm.mean())  # level-normalised envelope
    return np.array(out)
def travel(tname, aname, bname, waypoints):
    T, A, B = vowel_feats(tname), vowel_feats(aname), vowel_feats(bname)
    n = sum(PH); print(f"\n{tname}: projection onto {aname}->{bname} per vowel (embed path position in brackets)")
    for k, v in enumerate(VOW):
        c = (starts[v] + PH[v] / 2) / n
        dvec = B[k] - A[k]; p = float(np.dot(T[k] - A[k], dvec) / np.dot(dvec, dvec))
        res = float(np.linalg.norm((T[k] - A[k]) - p * dvec) / np.linalg.norm(dvec))
        print(f"  vowel{k} pos={c:.2f} [{waypoints(c)}] proj={p:+.2f} off-line={res:.2f}")
travel("t01", "c01", "t03", lambda c: f"emb path {c*2:.2f} of orig->vivid->mature")
travel("t07", "c01", "t03", lambda c: "cute->dark (projected on orig->mature axis, for reference only)")
# static extrapolation: where do t02 (vivid), t04 (2v-o), t05 (3v-2o) fall on the orig->vivid axis?
A, B = vowel_feats("c01"), vowel_feats("t02")
for name, emb_pos in [("t04", 2.0), ("t05", 3.0), ("t08", None), ("c04", None), ("c09", None)]:
    T = vowel_feats(name); ps = []
    for k in range(len(VOW)):
        dvec = B[k] - A[k]; ps.append(float(np.dot(T[k] - A[k], dvec) / np.dot(dvec, dvec)))
    print(f"\n{name}: projection on orig->vivid axis per vowel {np.round(ps,2).tolist()} (embed position {emb_pos})")
# run-to-run noise floor: distance between two clips that differ only in sampler noise is not available;
# report per-vowel envelope distance between endpoints as the scale.
print("\nendpoint distance orig-vivid per vowel:", np.round(np.linalg.norm(B - A, axis=1), 2).tolist())
print("endpoint distance orig-mature per vowel:", np.round(np.linalg.norm(vowel_feats('t03') - A, axis=1), 2).tolist())
