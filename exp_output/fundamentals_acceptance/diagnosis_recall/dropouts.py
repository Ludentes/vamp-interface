"""Find near-silences inside a take: 50 ms RMS more than 34 dB under the 85th-percentile level (a median
reference goes blind when much of the take is silent: spike_blues_phrase, 2026-12-23), lasting >= 150 ms, ignoring the
first and last 2 s. Usage: python -I dropouts.py FILE..."""
import sys, numpy as np, soundfile as sf
for p in sys.argv[1:]:
    x, sr = sf.read(p, always_2d=True); x = x.mean(1); h = int(.05 * sr); n = len(x) // h
    db = 20 * np.log10(np.sqrt((x[:n*h].reshape(n, h) ** 2).mean(1)) + 1e-9); med = np.percentile(db, 85); low = db < med - 34
    out = []; i = 0
    while i < n:
        if low[i]:
            j = i
            while j < n and low[j]: j += 1
            if (j - i) * .05 >= .15 and i * .05 > 2 and j * .05 < n * .05 - 2: out.append(f"{i*.05:.2f}-{j*.05:.2f}s ({db[i:j].min()-med:.0f} dB)")
            i = j
        else: i += 1
    print("/".join(p.split("/")[-2:]), "|", "; ".join(out) or "none")
