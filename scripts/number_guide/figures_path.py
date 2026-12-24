"""Pictures of real data for the other chapters of the number guide. .venv-music/bin/python scripts/number_guide/figures_path.py exp_output/number_guide docs/number-guide/img"""
import json, sys
from pathlib import Path
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
N, O = Path(sys.argv[1]), Path(sys.argv[2]); plt.rcParams.update({"font.size": 9, "figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False}); j = lambda p: json.load(open(N / p))
save = lambda f, n: (f.tight_layout(), f.savefig(O / n), plt.close(f)); BLUE, ORANGE, GREY = "#2a6fbb", "#d9730d", "#999999"
# singer: the pitch line and the mel picture of the word
S = np.load(N / "singer/singer.npz"); J = j("singer/singer.json"); FR = 512 / 44100; off = J["t0_ms"] / 1000 - 240 / 132; t = off + np.arange(len(S["midi"])) * FR; w = (t > 3.9) & (t < 5.35)
fig, ax = plt.subplots(2, 1, figsize=(8, 5.6), sharex=True, gridspec_kw={"height_ratios": [1, 1.5]}); ax[0].step(t[w], S["base"][w], color=GREY, lw=1, label="note with its 80 ms glide"); ax[0].plot(t[w], (S["base"] + S["pitd"])[w], color=BLUE, lw=1.2, label="+ what the pitch network adds"); ax[0].plot(t[w], S["midi"][w], color=ORANGE, lw=1.6, label="+ our vibrato = sung pitch")
ax[0].set_ylabel("pitch (MIDI)"); ax[0].set_yticks([66, 67], ["66 = F#4", "67 = G4"]); ax[0].legend(frameon=False, fontsize=8); ax[1].imshow(S["mel"][w].T, origin="lower", aspect="auto", cmap="magma", extent=[t[w][0], t[w][-1], 0, 128]); ax[1].set_ylabel("mel band"); ax[1].set_xlabel("time in the guide, s")
e = off + np.cumsum([0] + J["dur_frames"]) * FR; i0 = [i for i in range(len(J["segs"])) if J["segs"][i:i + 3] == ["ru/f", "ru/l", "ru/e"]][0]
for i in range(i0, i0 + 6): ax[1].axvline(e[i], color="w", lw=.7); ax[0].axvline(e[i], color="#ddd", lw=.7, zorder=0); ax[1].text((e[i] + e[i + 1]) / 2, 119, J["segs"][i][3:], color="w", ha="center", fontsize=9)
save(fig, "singer-word.png")
# mix: voice, band before, band after
f = np.linspace(0, 24000, 513); hop = 256 / 48000; M = np.load(N / "mix/mix.npz"); a, b = int(3.98 / hop), int(5.29 / hop); fig, ax = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True); k = f <= 10000
for x, m, n in zip(ax, (M["V"], M["B"], M["C"]), ("voice", "band before carving", "band after carving")): im = x.imshow(20 * np.log10(m[k][:, a:b] + 1e-4), origin="lower", aspect="auto", cmap="magma", vmin=-50, vmax=30, extent=[3.98, 5.29, 0, 10]); x.set_title(n, loc="left"); x.set_xlabel("time, s"); x.axhline(8, color="w", lw=1.2, ls=(0, (2, 2))); x.axhline(.25, color="w", lw=1.2, ls=(0, (2, 2)))
ax[0].set_ylabel("frequency, kHz"); fig.colorbar(im, ax=ax, label="dB", shrink=.9); fig.savefig(O / "mix-carving.png", bbox_inches="tight"); plt.close(fig)
# latent: reach of one frame, and channels of the word
import torch
V = torch.load(N / "chiA_s6/vae.pt", weights_only=False); d = V["frame108_effect"].numpy(); tt = np.arange(len(d)) / 48000; q = (tt > 3.95) & (tt < 4.75); fig, ax = plt.subplots(1, 2, figsize=(10, 3.2)); ax[0].plot(tt[q][::8], np.maximum.reduceat(d[q], np.arange(0, q.sum(), 8)), color=BLUE, lw=.8); ax[0].axvspan(4.32, 4.36, color=ORANGE, alpha=.35, label="the frame itself, 40 ms"); ax[0].legend(frameon=False, fontsize=8); ax[0].set_xlabel("time in the song, s"); ax[0].set_ylabel("change of the sound"); ax[0].set_title("Erase one latent frame: where does the sound change?", loc="left")
c = np.array(V["channel_effect"]); ax[1].bar(range(64), c, color=[ORANGE if i in np.argsort(c)[-4:] else BLUE for i in range(64)]); [ax[1].text(i, c[i], str(i), ha="center", va="bottom", fontsize=7) for i in np.argsort(c)[-4:]]; ax[1].set_xlabel("latent channel"); ax[1].set_ylabel("change of the sound"); ax[1].set_title("Erase one channel over the word", loc="left"); save(fig, "latent-reach.png")
# codes: which digits occur
R = j("rounding/rounding.json"); fig, ax = plt.subplots(1, 3, figsize=(10, 3), sharey=False)
for x, (h, n) in zip(ax, ((R["planner_digits"], "ACE's own planner (300 codes)"), (R["guide"]["authors"], "our guide, authors' rounding (328)"), (R["guide"]["comfyui"], "our guide, ComfyUI's rounding (328)"))): x.bar(range(8), h[0], color=[ORANGE if i in (0, 7) else BLUE for i in range(8)]); x.set_title(n, loc="left", fontsize=9); x.set_xlabel("digit in slot 0"); [x.text(i, v, str(v), ha="center", va="bottom", fontsize=8) for i, v in enumerate(h[0])]
ax[0].set_ylabel("how often"); save(fig, "codes-digits.png")
# words: how alike copies are, layer by layer
W = j("chiA_s6/words.json"); fig, ax = plt.subplots(figsize=(7, 3.1)); ax.plot(W["same_fl_by_layer"], "o-", color=BLUE, label="« фл» of the first and the last verse"); ax.plot(W["stress_marks_alike_by_layer"], "s-", color=ORANGE, label="20 stress marks, all pairs"); ax.set_xticks(range(9), ["in"] + [str(i) for i in range(8)]); ax.set_xlabel("after layer of the lyric encoder"); ax.set_ylabel("likeness (cosine)"); ax.set_ylim(0, 1.05); ax.legend(frameon=False); save(fig, "words-layers.png")
# judges: pitch against the score, and the recogniser's letters
Jd = j("chiA_s6/judges.json"); fig, ax = plt.subplots(2, 1, figsize=(8, 4.2), sharex=True, gridspec_kw={"height_ratios": [2, 1]}); P = [p for p in Jd["pitch_fine"] if p[1] is not None]; ax[0].plot([p[0] for p in P], [p[1] for p in P], ".", color=BLUE, ms=4, label="sung in the cover"); [ax[0].fill_between([n[0], n[1]], n[2] - .5, n[2] + .5, color=ORANGE, alpha=.25, lw=0) for n in Jd["notes"]]; ax[0].plot([], [], color=ORANGE, alpha=.4, lw=8, label="score note ± half a semitone"); ax[0].set_yticks([66, 67], ["F#4", "G4"]); ax[0].set_ylim(64, 69); ax[0].legend(frameon=False, fontsize=8)
for c in Jd["ctc"]:
    if c[1] not in ("_", " "): ax[1].bar(c[0], c[2], width=.036, color=BLUE); ax[1].text(c[0], c[2] + .04, c[1], ha="center", fontsize=10)
ax[1].set_ylim(0, 1.35); ax[1].set_ylabel("chance"); ax[1].set_xlabel("time in the cover, s"); ax[1].set_xlim(3.88, 5.32); save(fig, "judges-word.png")
# learning: promise and result of a step through the decoder
L = j("chiA_s6/learning.json")["dec"]["steps"]; fig, ax = plt.subplots(figsize=(5.6, 3.2)); x = [s["rel"] * 100 for s in L]; ax.loglog(x, [s["promised_db"] for s in L], "s--", color=ORANGE, label="promised by the gradient"); ax.loglog(x, [s["measured_db"] for s in L], "o-", color=BLUE, label="measured"); ax.set_xlabel("size of the change, % of the latent"); ax.set_ylabel("louder in 2-4 kHz, dB"); ax.legend(frameon=False); save(fig, "learning-decoder.png")
