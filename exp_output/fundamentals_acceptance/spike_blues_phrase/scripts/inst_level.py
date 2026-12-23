"""Is there any band in the cover? RMS of the separator's instrumental stem minus RMS of its vocal stem, dB, whole take.
Run with .venv-music/bin/python -I."""
import numpy as np, soundfile as sf
S = "/home/newub/w/vamp-interface/exp_output/fundamentals_acceptance/spike_blues_phrase/vocals"
rms = lambda p: np.sqrt((sf.read(p)[0] ** 2).mean())
print("| arm | instrumental minus vocal dB, s1..s8 | median |\n|---|---|---|")
for a in ("t90l", "p60", "p76", "p90"):
    d = [20 * np.log10(rms(f"{S}/_inst/{a}_s{s}.flac") / rms(f"{S}/{a}_s{s}.flac")) for s in range(1, 9)]
    print(f"| {a} | " + " ".join(f"{x:.0f}" for x in d) + f" | {np.median(d):.1f} |")
