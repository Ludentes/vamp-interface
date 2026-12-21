"""Where is the metallic ringing? Top narrow peaks (LTAS minus ~270 Hz moving average, 2-8 kHz),
the same construction as music_eval.spectral peak_ringing_db, on the full mix. Usage: ringing_peaks.py file...
If the peaks sit at the same frequencies across takes, songs and languages, the ringing is a fixed
resonance of the generator/decoder and a notch can remove it."""
import sys, numpy as np, librosa
from scipy.ndimage import uniform_filter1d
n_fft = 4096
for p in sys.argv[1:]:
    y, sr = librosa.load(p, sr=44100, mono=True)
    S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=1024)) ** 2
    tot = S.sum(0); S = S[:, tot > np.percentile(tot, 30)]
    f = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    l = 10 * np.log10(S.mean(1) + 1e-15); d = l - uniform_filter1d(l, size=25)
    b = np.where((f >= 2000) & (f < 8000))[0]
    pk = [i for i in b if d[i] >= d[i-1] and d[i] >= d[i+1]]
    pk = sorted(pk, key=lambda i: -d[i])[:5]
    print(p.split('/')[-1][:60], ' '.join(f"{f[i]:.0f}Hz:{d[i]:.1f}" for i in pk))
