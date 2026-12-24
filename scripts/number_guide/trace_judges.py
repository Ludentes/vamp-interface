"""What the judges see and compute at «флешки» in one take: pitch, recogniser letters, the harmonic measure. Uses the harness's own functions.
  bash scripts/music_eval/uvrun.sh python scripts/number_guide/trace_judges.py AUDIO SCORE.mid HARNESS.json OUT.json"""
import json, math, sys
import numpy as np, librosa
sys.path.insert(0, ".")
from scripts.music_eval import pitch as P, audio as A, asr
wav, mid, har, out = sys.argv[1:5]; J = {}; a, b = 3.98, 5.29; H = json.load(open(har)); segs = H["vocal_segments"]
v, _ = A.separate(wav); f0, per = P.f0_track(v, A.SR); f = P.mask_to_segments(f0, segs); m = 69 + 12 * np.log2(f / 440); N = P.read_midi_notes(mid); J["notes"] = [n for n in N if a < (n[0] + n[1]) / 2 < b]
J["sr"] = A.SR; J["pitch_frames"] = [[round(t, 2), None if np.isnan(m[int(round(t * 100))]) else round(float(f[int(round(t * 100))]), 1), None if np.isnan(m[int(round(t * 100))]) else round(float(m[int(round(t * 100))]), 2), round(float(per[int(round(t * 100))]), 2)] for t in np.arange(4.0, 5.3, .1)]
J["pitch_fine"] = [[round(k / 100, 2), None if np.isnan(m[k]) else round(float(m[k]), 2)] for k in range(390, 532)]
for n in J["notes"]: x = m[int(n[0] * 100):int(n[1] * 100)]; x = x[~np.isnan(x)]; J.setdefault("note_medians", []).append([n[2], round(float(np.median(x)), 2), len(x), round(float((abs(x - n[2]) < .5).mean()), 3)])
J["melody"] = P.melody(f, N)
# recogniser letters: the CTC head's best symbol every 40 ms
v16 = librosa.resample(v, orig_sr=A.SR, target_sr=16000).astype(np.float32); s0, s1 = segs[0]; clip = v16[int(s0 * 16000):int(s1 * 16000)]; print(asr.gigaam_clip(clip, "ru"))
import torch
g = asr._M["v4_ctc"]; J["gigaam_params"] = sum(p.numel() for p in g.parameters()); x = torch.from_numpy(clip)[None].to(next(g.parameters()).device)
with torch.no_grad():
    e, el = g.forward(x, torch.tensor([x.shape[1]], device=x.device)); lp = g.heads["raw"](e.float())[0].float().cpu()
voc = g.decodings["raw"].tokenizer.vocab; T = lp.shape[0]; hop = len(clip) / 16000 / T; J["ctc_hop_s"] = hop; J["vocab"] = len(voc) if voc is not None else lp.shape[1]; blank = lp.shape[1] - 1
sym = lambda i: "_" if i == blank else (voc[i] if voc is not None else str(i)); p = lp.exp(); J["prob_sum_check"] = float(p.sum(-1).mean())
J["ctc"] = [[round(s0 + k * hop, 2), sym(int(p[k].argmax())), round(float(p[k].max()), 3)] + [[sym(int(i)), round(float(p[k][i]), 3)] for i in p[k].topk(3).indices[1:]] for k in range(T) if a - .1 < s0 + k * hop < b + .1]
J["ctc_text"] = "".join(sym(int(i)) for i in p.argmax(-1))
k1 = int((5.36 - s0) / hop); en = lambda w: torch.tensor([voc.index(c) for c in w]); ctc = lambda w: float(torch.nn.functional.ctc_loss(lp[:k1, None], en(w)[None], [k1], [len(w)], blank=blank, reduction="sum")); J["ctc_loss"] = {w: round(ctc(w), 3) for w in ("бросьте пульты бросьте флешки ", "бросьте пульты бросьте флэшки ", "бросьте пульты бросьте фишки ", "бросьте пульты бросьте ")}; J["ctc_frames"] = k1
S = np.abs(librosa.stft(v, n_fft=2048, hop_length=512)) ** 2; fr = librosa.fft_frequencies(sr=A.SR, n_fft=2048); k = int(4.32 * A.SR / 512); f1 = f[int(4.32 * 100)]; J["f0_432"] = float(f1); band = (fr >= 4000) & (fr < 8000); h = fr[band] / f1; on = abs(h - np.round(h)) < .15; J["harm_432"] = [float(10 * np.log10(S[band, k][on].mean())), float(10 * np.log10(S[band, k][~on].mean())), int(on.sum()), int((~on).sum())]
J["scores"] = {k: H["dims"][k] for k in ("artifacts", "aesthetics", "timbre")}; J["recall"] = H["dims"]["intelligibility"]["asr"]["gigaam"]["word_recall"]
json.dump(J, open(out, "w"), ensure_ascii=False, indent=1, default=float); print(json.dumps(J, ensure_ascii=False, default=float)[:5000])
