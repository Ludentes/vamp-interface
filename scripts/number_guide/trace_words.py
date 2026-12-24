"""Words and caption with real tensors, for the number guide: token numbers, their 1024 numbers, the lyric encoder's 8 layers, how a word's vector depends on its neighbours.
  /home/newub/w/ComfyUI/.venv/bin/python scripts/number_guide/trace_words.py TRACE.pt TAKE.json OUT.json"""
import json, os, sys
from pathlib import Path
tr, take, out = (Path(p).resolve() for p in sys.argv[1:4]); C = "/home/newub/w/ComfyUI"; os.chdir(C); sys.path[:0] = [C]; sys.argv = sys.argv[:1]
import torch, nodes                                                            # noqa: E402
from comfy_extras import nodes_ace                                            # noqa: E402
import comfy.model_management as mm                                           # noqa: E402
T = torch.load(tr, weights_only=False); I = {k: v["inputs"] for k, v in json.loads(take.read_text())["workflow"].items()}; cos = lambda a, b: float(torch.cosine_similarity(a.float(), b.float(), -1)); J = {}
r = lambda v, n=6: [round(float(x), 3) for x in v[:n]]
with torch.no_grad():
    model, clip, vae = nodes.CheckpointLoaderSimple().load_checkpoint(I["1"]["ckpt_name"]); enc = {k: v for k, v in I["2"].items() if k != "clip"}
    def raw(lyr=None, tags=None): c = nodes_ace.TextEncodeAceStepAudio15.execute(clip=clip, **{**enc, **({"lyrics": lyr} if lyr is not None else {}), **({"tags": tags} if tags else {})}).args[0]; return c[0][0], c[0][1]["conditioning_lyrics"]
    cap, lyr = raw(); J["caption_shape"], J["lyric_shape"] = list(cap.shape), list(lyr.shape); S, ids = T["str_lyrics"], T["ids_lyrics"]; w = [i for i, s in enumerate(S) if s == " фл"]; J["fl_positions"] = w; a = w[0]
    J["word_tokens"] = [[ids[i], S[i], r(lyr[0, i])] for i in range(a, a + 4)]; J["same_fl_before_encoder"] = cos(lyr[0, w[0]], lyr[0, w[1]])
    mm.load_model_gpu(model); dm = model.model.diffusion_model; le = dm.encoder.lyric_encoder; H = []; hs = [l.register_forward_hook(lambda m, i, o: H.append(o.detach().float().cpu()[0])) for l in le.layers]; hs.append(le.embed_tokens.register_forward_hook(lambda m, i, o: H.insert(0, o.detach().float().cpu()[0])))
    L = le(lyr.to("cuda", torch.bfloat16)).float().cpu()[0]; [h.remove() for h in hs]; J["encoder_params"] = sum(p.numel() for p in le.parameters()); J["text_projector_params"] = sum(p.numel() for p in dm.encoder.text_projector.parameters())
    M = T["memory_raw"][0]; J["check_first_269_rows"] = cos(L.flatten(), M[:269].flatten()); J["word_after"] = [r(L[i]) for i in range(a, a + 4)]
    J["same_fl_by_layer"] = [round(cos(h[w[0]], h[w[1]]), 3) for h in H]; st = [i for i, s in enumerate(S) if s == "\u0301"]; J["stress_marks"] = len(st); pair = lambda h: float(torch.stack([torch.cosine_similarity(h[i], h[j], 0) for i in st[:20] for j in st[:20] if i < j]).mean()); J["stress_marks_alike_by_layer"] = [round(pair(h), 3) for h in H]
    # change one neighbour: does «фл» notice?
    base = le(lyr.to("cuda", torch.bfloat16)).float().cpu()[0]; txt = enc["lyrics"]; alt = txt.replace("Бро́сьте пу́льты", "Бро́сьте но́ты", 1); assert alt != txt; l2 = raw(alt)[1]; n2 = lyr.shape[1] - l2.shape[1]; q = le(l2.to("cuda", torch.bfloat16)).float().cpu()[0]; J["other_first_word"] = {"shift": n2, "cos_fl": cos(base[a], q[a - n2]), "cos_e": cos(base[a + 1], q[a + 1 - n2]), "cos_last": cos(base[-20], q[-20])}
    # no stress mark on the word
    J["caption_tokens"] = len(T["str_qwen3_06b"]); d = cap[0]; dm_c = dm.encoder.text_projector(cap.to("cuda", torch.bfloat16)).float().cpu()[0]; J["caption_check"] = cos(dm_c.flatten(), M[270:].flatten()); cs = T["str_qwen3_06b"]; j = cs.index(" jazz"); J["jazz"] = [T["ids_qwen3_06b"][j], r(d[j])]; j2 = [i for i, s in enumerate(cs) if s == " jazz"][1]; J["jazz_vs_second_jazz"] = cos(d[j], d[j2])
    c2 = raw(tags=enc["tags"].replace("medium swing jazz standard", "sad slow jazz ballad"))[0][0]; J["jazz_after_other_words"] = cos(d[j], c2[[i for i in range(len(c2))][[clip.tokenizer.qwen3_06b.tokenizer.decode([int(p[0])]) for p in clip.tokenize(enc["tags"].replace("medium swing jazz standard", "sad slow jazz ballad"), lyrics="x")["qwen3_06b"][0]].index(" jazz")]])
    J["lengths"] = {"lyric_median": float(M[:269].norm(dim=-1).median()), "timbre": float(M[269].norm()), "caption_median": float(M[270:].norm(dim=-1).median())}
    J["wrong_e"] = {s: [int(p[0]) for p in clip.tokenize("x", lyrics=s)["lyrics"][0]][7:-2] for s in ("фле́шки", "флэ́шки", "флэшки")}; J["wrong_e_text"] = {k: [clip.tokenizer.qwen3_06b.tokenizer.decode([i]) for i in v] for k, v in J["wrong_e"].items()}
    pos = [(i, s) for i, s in enumerate(cs)]; J["caption_len_note"] = len(cs)
out.write_text(json.dumps(J, ensure_ascii=False, indent=1)); print(json.dumps(J, ensure_ascii=False))
