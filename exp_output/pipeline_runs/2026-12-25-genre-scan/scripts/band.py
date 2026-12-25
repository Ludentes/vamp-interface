"""How much band is in each cover: level against the voice, bass (<150 Hz) and drums (percussive share, hits per second). Reads the bench's separated stems."""
import json, sys, statistics as st
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import librosa, numpy as np
REPO = Path(__file__).resolve().parents[4]; R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(REPO))
from scripts.music_eval import audio as A
rms = lambda y: 20 * np.log10(np.sqrt((y ** 2).mean()) + 1e-9)
def one(f):
    v, b = A.separate(f); sr = A.SR
    S = np.abs(librosa.stft(b.astype("f4"))); h, p = librosa.decompose.hpss(S); lo = librosa.fft_frequencies(sr=sr) < 150
    on = librosa.onset.onset_detect(onset_envelope=librosa.onset.onset_strength(S=librosa.power_to_db(p ** 2), sr=sr), sr=sr)
    return Path(f).name.replace("_00001.flac", ""), dict(band_db=rms(b) - rms(v), bass_db=10 * np.log10((S[lo] ** 2).sum() / (S ** 2).sum()), perc=float((p ** 2).sum() / (S ** 2).sum()), hits=len(on) / (len(b) / sr))
if __name__ == "__main__":
    fs = [json.loads(p.read_text())["file"] for p in sorted((R / "results/harness").glob("[vh]_*.json"))]
    P = sorted(map(str, (R / "audio/cover").glob("p_*_s[1-3]_*.flac"))); [A.separate(f) for f in P]; fs += P   # three free takes per genre, for comparison
    with ProcessPoolExecutor(8) as ex: out = list(ex.map(one, fs))
    d = defaultdict(list); [d[n.rsplit("_s", 1)[0]].append(x) for n, x in out]
    for c, xs in d.items(): print(f"{c:9s}", {k: round(st.median(float(x[k]) for x in xs), 2) for k in xs[0]})
    json.dump({n: {k: float(v) for k, v in x.items()} for n, x in out}, open(R / "results/band.json", "w"), indent=1)
