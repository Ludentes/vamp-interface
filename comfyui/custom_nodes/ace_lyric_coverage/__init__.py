"""ACE-Step 1.5 lyric-coverage score (AAS) as a ComfyUI node.

Port of the upstream ACE-Step-1.5 Attention Alignment Score (tech report arXiv 2602.00744 sec. 4.2)
to ComfyUI's own ACE-Step 1.5 implementation (comfy/ldm/ace/ace_step15.py).

Upstream pin: github.com/ace-step/ACE-Step-1.5 @ 2e59c9d00d62c86ddb3d3b779203a20663f001f7.
Upstream paths below are relative to that clone. Citations are "file:line".

What it does (same as upstream LyricScoreMixin.get_lyric_score, lyric_score.py:14-190):
  * builds two DiT inputs from the final latent x0 and seeded noise n:
      "lm"  row: x = n,                         t = 1            (lyric_score.py:70-81)
      "dit" row: x = t*n + (1-t)*x0, t = 1/steps                (lyric_score.py:70-74)
  * runs the DiT with r = t (lyric_score.py:97-110), one batch-1 pass per row (see note in score()), capturing the cross-attention
    probabilities of the fixed heads {2:[6], 3:[10,11], 4:[3], 5:[8,9], 6:[8]}
    (lyric_alignment_common.py:12); stops after layer 6 (upstream's enable_early_exit,
    modeling_acestep_v15_turbo.py:1458-1464; the attentions of layers <= 6 do not depend on later layers);
  * slices the lyric-token rows: tokens after the "# Languages\\n{lang}\\n\\n# Lyric\\n" header and before
    the first <|endoftext|> (lyric_alignment_common.py:85-106);
  * scores with MusicLyricScorer (dit_score.py): head mean, min-max, energy^2 for DTW, coverage /
    monotonicity / path confidence, final = cov^2 * mono^2 * conf (dit_score.py:57-329);
  * line timestamps with MusicStampsAligner (dit_alignment.py:55-373, violence 2.0, medfilt 1,
    lyric_timestamp.py:105-114).

Our additions (not upstream, marked "OURS"): a per-line breakdown of the upstream energy matrix
(coverage, peak energy, path confidence and DTW frames per line), and timing / VRAM in the output.
"""
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import comfy.model_management
import comfy.sampler_helpers

try:
    import numba
except ImportError:  # pragma: no cover
    numba = None

# lyric_alignment_common.py:12 — default heads for the 2B DiT (24 layers, 16 heads).
DEFAULT_LAYERS_CONFIG = {2: [6], 3: [10, 11], 4: [3], 5: [8, 9], 6: [8]}
ENDOFTEXT = 151643  # lyric_alignment_common.py:101


# ---------------------------------------------------------------- DTW (_dtw.py:11-86)
def _dtw_py(x):
    N, M = x.shape
    cost = np.ones((N + 1, M + 1), dtype=np.float32) * np.inf
    trace = -np.ones((N + 1, M + 1), dtype=np.float32)
    cost[0, 0] = 0
    for j in range(1, M + 1):
        for i in range(1, N + 1):
            c0 = cost[i - 1, j - 1]
            c1 = cost[i - 1, j]
            c2 = cost[i, j - 1]
            if c0 < c1 and c0 < c2:
                c, t = c0, 0
            elif c1 < c0 and c1 < c2:
                c, t = c1, 1
            else:
                c, t = c2, 2
            cost[i, j] = x[i - 1, j - 1] + c
            trace[i, j] = t
    return _backtrace_py(trace, N, M)


def _backtrace_py(trace, N, M):
    trace[0, :] = 2
    trace[:, 0] = 1
    max_path_len = N + M
    path = np.zeros((2, max_path_len), dtype=np.int32)
    i, j = N, M
    path_idx = max_path_len - 1
    while i > 0 or j > 0:
        path[0, path_idx] = i - 1
        path[1, path_idx] = j - 1
        path_idx -= 1
        t = trace[i, j]
        if t == 0:
            i -= 1
            j -= 1
        elif t == 1:
            i -= 1
        elif t == 2:
            j -= 1
        else:
            break
    return path[:, path_idx + 1:max_path_len]


if numba is not None:
    _backtrace = numba.jit(nopython=True)(_backtrace_py)

    @numba.jit(nopython=True)
    def _dtw_nb(x):
        N, M = x.shape
        cost = np.ones((N + 1, M + 1), dtype=np.float32) * np.inf
        trace = -np.ones((N + 1, M + 1), dtype=np.float32)
        cost[0, 0] = 0
        for j in range(1, M + 1):
            for i in range(1, N + 1):
                c0 = cost[i - 1, j - 1]
                c1 = cost[i - 1, j]
                c2 = cost[i, j - 1]
                if c0 < c1 and c0 < c2:
                    c, t = c0, 0
                elif c1 < c0 and c1 < c2:
                    c, t = c1, 1
                else:
                    c, t = c2, 2
                cost[i, j] = x[i - 1, j - 1] + c
                trace[i, j] = t
        return _backtrace(trace, N, M)

    def dtw_cpu(x):
        return _dtw_nb(np.ascontiguousarray(x))
else:
    dtw_cpu = _dtw_py


def median_filter(x, filter_width):  # _dtw.py:89-110
    pad_width = filter_width // 2
    if x.shape[-1] <= pad_width:
        return x
    if x.ndim == 2:
        x = x[None, :]
    x = F.pad(x, (filter_width // 2, filter_width // 2, 0, 0), mode="reflect")
    result = x.unfold(-1, filter_width, 1).sort()[0][..., filter_width // 2]
    if result.ndim > 2:
        result = result.squeeze(0)
    return result


# ---------------------------------------------------------------- scorer (dit_score.py)
def token_type_mask(decode, token_ids):  # dit_score.py:32-55
    decoded = [decode([tid]) for tid in token_ids]
    mask = np.ones(len(token_ids), dtype=np.int32)
    in_bracket = False
    for i, s in enumerate(decoded):
        if "[" in s:
            in_bracket = True
        if in_bracket:
            mask[i] = 0
        if "]" in s:
            in_bracket = False
            mask[i] = 0
    return mask


def select_heads(weights, cfg):
    """weights: [layers, heads, tokens, frames] -> [n_sel, tokens, frames] (dit_score.py:83-93)."""
    sel = []
    for layer_idx, heads in cfg.items():
        for h in heads:
            if layer_idx < weights.shape[0] and h < weights.shape[1]:
                sel.append(weights[layer_idx, h])
    return torch.stack(sel, 0) if sel else None


def score_preprocess(weights_stack, medfilt_width=1):  # dit_score.py:95-115
    avg = weights_stack.mean(dim=0)
    energy = median_filter(avg, filter_width=medfilt_width).numpy()
    e_min, e_max = energy.min(), energy.max()
    if e_max - e_min > 1e-9:
        energy = (energy - e_min) / (e_max - e_min)
    else:
        energy = np.zeros_like(energy)
    calc = energy ** 2
    return calc, energy


def alignment_metrics(energy, path_coords, type_mask, time_weight=0.01, overlap_frames=9.0,
                      instrumental_weight=1.0):  # dit_score.py:117-214
    energy = torch.as_tensor(energy).to(torch.float64)
    path_coords = torch.as_tensor(path_coords).long()
    type_mask = torch.as_tensor(type_mask).long()
    rows, cols = energy.shape
    is_lyr = type_mask == 1
    row_max = energy.max(dim=1).values
    total = is_lyr.sum().double()
    valid = is_lyr & (row_max > 0.1)
    coverage = valid.sum().double() / total if total > 0 else torch.tensor(1.0, dtype=torch.float64)

    col_idx = torch.arange(cols, dtype=torch.float64)
    w = torch.where(energy > time_weight, energy, torch.zeros_like(energy))
    sum_w = w.sum(dim=1)
    sum_t = (w * col_idx).sum(dim=1)
    centroids = torch.full((rows,), -1.0, dtype=torch.float64)
    vm = sum_w > 1e-9
    centroids[vm] = sum_t[vm] / sum_w[vm]
    sung = centroids[is_lyr & (centroids >= 0)]
    if sung.shape[0] > 1:
        mono = (sung[1:] >= (sung[:-1] - overlap_frames)).double().sum() / (sung.shape[0] - 1)
    else:
        mono = torch.tensor(1.0, dtype=torch.float64)

    if path_coords.shape[0] > 0:
        pr, pc = path_coords[:, 0], path_coords[:, 1]
        pe = energy[pr, pc]
        sw = torch.ones_like(pe)
        sw[type_mask[pr] == 0] = instrumental_weight
        conf = (pe * sw).sum() / sw.sum() if sw.sum() > 0 else torch.tensor(0.0, dtype=torch.float64)
    else:
        conf = torch.tensor(0.0, dtype=torch.float64)
    return float(coverage), float(mono), float(conf)


def lyrics_score(weights, token_ids, decode, cfg):
    """MusicLyricScorer.lyrics_alignment_info + calculate_score (dit_score.py:216-329)."""
    stack = select_heads(weights.cpu().float(), cfg)
    calc, energy = score_preprocess(stack, medfilt_width=1)  # lyric_score.py:179 medfilt_width=1
    tmask = token_type_mask(decode, token_ids)
    if len(tmask) != energy.shape[0]:
        tmask = np.ones(energy.shape[0], dtype=np.int32)
    ti, fi = dtw_cpu(-calc.astype(np.float32))
    path = np.stack([ti, fi], axis=1)
    cov, mono, conf = alignment_metrics(energy, path, tmask)
    final = float(np.clip((cov ** 2) * (mono ** 2) * conf, 0.0, 1.0))
    return {"lyrics_score": round(final, 4), "coverage": cov, "monotonicity": mono,
            "path_confidence": conf}, energy, path, tmask


# ---------------------------------------------------------------- timestamps (dit_alignment.py)
def bidirectional_consensus(weights_stack, violence_level=2.0, medfilt_width=1):  # dit_alignment.py:55-101
    row_prob = F.softmax(weights_stack, dim=-1)
    col_prob = F.softmax(weights_stack, dim=-2)
    p = row_prob * col_prob
    p = torch.relu(p - violence_level * torch.quantile(p, 0.5, dim=-1, keepdim=True))
    p = torch.relu(p - violence_level * torch.quantile(p, 0.5, dim=-2, keepdim=True))
    p = p ** 2
    energy = p.mean(dim=0).cpu().numpy()
    std, mean = torch.std_mean(p, unbiased=False)
    wp = (p - mean) / (std + 1e-9)
    wp = median_filter(wp, filter_width=medfilt_width)
    calc = wp.mean(dim=0).numpy()
    return calc, energy


def decode_incremental(decode_many, token_ids):  # dit_alignment.py:199-238
    out, prev = [], b""
    for i in range(len(token_ids)):
        cur = decode_many(token_ids[:i + 1]).encode("utf-8", errors="surrogatepass")
        if len(cur) >= len(prev):
            try:
                out.append(cur[len(prev):].decode("utf-8"))
            except UnicodeDecodeError:
                out.append("")
        else:
            out.append("")
        prev = cur
    return out


def token_timestamps(calc, token_ids, total_seconds, decoded):  # dit_alignment.py:240-290
    n_frames = calc.shape[-1]
    ti, fi = dtw_cpu(-calc.astype(np.float64))
    spf = total_seconds / n_frames
    res = []
    for i in range(len(token_ids)):
        m = ti == i
        if not np.any(m):
            start = res[-1][1] if res else 0.0
            end = start
        else:
            times = fi[m] * spf
            start, end = float(times[0]), float(times[-1])
        if end < start:
            end = start
        res.append((start, end))
    return res


# ---------------------------------------------------------------- capture
class _EarlyExit(Exception):
    pass


def _make_capture_forward(attn, layer_idx, heads, store, last_layer):
    """Replacement for AceStepAttention.forward (comfy/ldm/ace/ace_step15.py:177-250) on cross-attention
    layers. Recomputes the softmax probabilities for the listed heads (eager attention, like upstream
    modeling_acestep_v15_turbo.py:355-356), then runs the stock forward for the output."""
    orig = attn.forward

    def forward(hidden_states, encoder_hidden_states=None, attention_mask=None, position_embeddings=None):
        bsz, q_len, _ = hidden_states.shape
        kv_len = encoder_hidden_states.shape[1]
        q = attn.q_norm(attn.q_proj(hidden_states).view(bsz, q_len, attn.num_heads, attn.head_dim)).transpose(1, 2)
        k = attn.k_norm(attn.k_proj(encoder_hidden_states).view(bsz, kv_len, attn.num_kv_heads, attn.head_dim)).transpose(1, 2)
        rep = attn.num_heads // attn.num_kv_heads  # repeat_kv: query head h uses kv head h // rep
        scale = attn.head_dim ** -0.5
        for h in heads:
            logits = torch.matmul(q[:, h].float(), k[:, h // rep].float().transpose(-1, -2)) * scale
            store[(layer_idx, h)] = torch.softmax(logits, dim=-1).cpu()  # [B, frames, enc_tokens]
        if layer_idx >= last_layer:
            raise _EarlyExit()
        return orig(hidden_states, encoder_hidden_states=encoder_hidden_states, attention_mask=attention_mask,
                    position_embeddings=position_embeddings)
    return forward


class AceStepLyricCoverage:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "clip": ("CLIP",),
            "positive": ("CONDITIONING",),
            "latent": ("LATENT",),
            "lyrics": ("STRING", {"multiline": True, "dynamicPrompts": False}),
            "language": ("STRING", {"default": "en"}),
            "inference_steps": ("INT", {"default": 8, "min": 1, "max": 1000}),
            "noise_seed": ("INT", {"default": 42, "min": 0, "max": 0xffffffffffffffff}),
        }, "optional": {
            "save_path": ("STRING", {"default": ""}),
        }}

    RETURN_TYPES = ("STRING", "FLOAT")
    RETURN_NAMES = ("report_json", "dit_score")
    FUNCTION = "score"
    OUTPUT_NODE = True
    CATEGORY = "audio/ace_step"

    def score(self, model, clip, positive, latent, lyrics, language, inference_steps, noise_seed, save_path=""):
        t0 = time.perf_counter()
        cfg = DEFAULT_LAYERS_CONFIG
        last_layer = max(cfg)

        # Exact lyric token ids, as TextEncodeAceStepAudio1.5 built them (comfy/text_encoders/ace15.py:262-275).
        toks = clip.tokenize("", lyrics=lyrics, language=language, generate_audio_codes=False)
        lyric_ids = [int(t[0]) for t in toks["lyrics"][0]]
        hf_tok = clip.tokenizer.qwen3_06b.tokenizer

        def decode_one(ids):
            return hf_tok.decode(ids)  # upstream: tokenizer.decode([tid]) (dit_score.py:43)

        def decode_many(ids):
            return hf_tok.decode(ids, skip_special_tokens=False)

        header_ids = [int(t[0]) for t in clip.tokenizer.qwen3_06b.tokenize_with_weights(
            f"# Languages\n{language}\n\n# Lyric\n", False, disable_weights=True)[0]]
        start_idx = len(header_ids)  # lyric_alignment_common.py:97-99
        end_idx = lyric_ids.index(ENDOFTEXT) if ENDOFTEXT in lyric_ids else len(lyric_ids)
        pure_ids = lyric_ids[start_idx:end_idx]
        header_ok = lyric_ids[:start_idx] == header_ids
        if not header_ok:  # a BPE merge across the header boundary would shift the lyric rows silently
            raise ValueError("lyric header tokens do not match the conditioning's lyric tokens; "
                             "check that the lyrics do not start with whitespace")

        lyr_cond = positive[0][1].get("conditioning_lyrics")
        if lyr_cond is not None and lyr_cond.shape[1] != len(lyric_ids):
            raise ValueError(f"lyrics input does not match the conditioning: {len(lyric_ids)} tokens vs "
                             f"conditioning_lyrics {tuple(lyr_cond.shape)}; wire the same lyrics/language")

        comfy.model_management.load_models_gpu([model])
        device = model.load_device
        base = model.model
        dtype = base.get_dtype_inference()
        x0 = latent["samples"][:1].to(device=device, dtype=torch.float32)  # [1, 64, T]
        g = torch.Generator(device=device).manual_seed(int(noise_seed))  # lyric_alignment_common.py:71-83
        noise = torch.randn(x0.shape, generator=g, device=device, dtype=torch.float32)
        t_last = 1.0 / inference_steps
        xt = torch.cat([noise, t_last * noise + (1.0 - t_last) * x0], 0)  # rows: lm, dit (lyric_score.py:70-81)
        tt = torch.tensor([1.0, t_last], device=device)

        conds = comfy.sampler_helpers.convert_cond(positive)
        params = dict(conds[0])
        params.update(device=device, noise=xt, latent_image=xt)
        extra = base.extra_conds(**params)
        # Batch 1 per row: ComfyUI's forward sets refer_audio_order_mask = zeros(B) (ace_step15.py:1129-1130),
        # so at B=2 both timbre tokens land in row 0 and row 1 gets two zero keys (ace_step15.py:453-482).
        # Upstream (lyric_score.py:83) gives each row exactly one timbre token; two batch-1 passes match that.
        kwargs = {k: v.process_cond(batch_size=1, device=device).cond for k, v in extra.items()}

        diff = base.diffusion_model
        layers = diff.decoder.layers
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            mem0 = torch.cuda.memory_allocated(device)
        t1 = time.perf_counter()
        row_stores = []
        for row in range(2):
            rs, patched = {}, []
            for li, heads in cfg.items():
                ca = layers[li].cross_attn
                patched.append((ca, "forward" in ca.__dict__, ca.__dict__.get("forward")))
                ca.forward = _make_capture_forward(ca, li, heads, rs, last_layer)
            try:
                with torch.inference_mode():
                    base.apply_model(xt[row:row + 1], tt[row:row + 1], **kwargs)
            except _EarlyExit:
                pass
            finally:
                for ca, had, f in patched:
                    if had:
                        ca.forward = f
                    else:
                        del ca.forward
            row_stores.append(rs)
        store = {k: torch.cat([row_stores[0][k], row_stores[1][k]], 0) for k in row_stores[0]}
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            peak = torch.cuda.max_memory_allocated(device)
        t2 = time.perf_counter()

        n_layers, n_heads = len(layers), layers[0].cross_attn.num_heads
        frames, enc_len = store[next(iter(store))].shape[1:]
        # Regression guard for the batch-2 timbre bug: each row must see lyrics | 1 timbre token | caption.
        expected_enc = len(lyric_ids) + 1 + kwargs["c_crossattn"].shape[1]
        if enc_len != expected_enc:
            raise ValueError(f"cross-attention length {enc_len} != lyrics+timbre+caption {expected_enc}")
        if end_idx > enc_len:
            raise ValueError("lyric indices out of bounds of the cross-attention sequence")
        total_seconds = x0.shape[-1] * 1920 / 48000.0

        results = {}
        mats = {}
        for row, name in ((0, "lm"), (1, "dit")):
            w = torch.zeros(n_layers, n_heads, end_idx - start_idx, frames)
            for (li, h), p in store.items():
                w[li, h] = p[row].transpose(0, 1)[start_idx:end_idx]  # [tokens, frames]
            res, energy, path, tmask = lyrics_score(w, pure_ids, decode_one, cfg)
            results[name] = res
            mats[name] = (w, energy, path, tmask)

        # Timestamps on the dit row (lyric_timestamp.py:69-121 uses t_last only).
        w, energy, path, tmask = mats["dit"]
        calc_ts, energy_ts = bidirectional_consensus(select_heads(w, cfg), 2.0, 1)
        decoded = decode_incremental(decode_many, pure_ids)
        stamps = token_timestamps(calc_ts, pure_ids, total_seconds, decoded)

        # OURS: per-line breakdown. Lines are split at tokens containing "\n" (dit_alignment.py:321-340).
        row_max = energy.max(axis=1)
        path_rows = path[:, 0]
        lines, cur = [], []
        for i, s in enumerate(decoded):
            cur.append(i)
            if "\n" in s or i == len(decoded) - 1:
                lines.append(cur)
                cur = []
        out_lines = []
        for idx in lines:
            text = decode_many([pure_ids[i] for i in idx]).strip()
            if not text:
                continue
            word_rows = [i for i in idx if tmask[i] == 1 and decoded[i].strip() and any(c.isalnum() for c in decoded[i])]
            is_tag = len(word_rows) == 0
            on_path = np.isin(path_rows, word_rows) if word_rows else np.zeros(len(path_rows), bool)
            pe = energy[path[on_path, 0], path[on_path, 1]] if on_path.any() else np.zeros(0)
            st = [stamps[i] for i in (word_rows or idx)]
            out_lines.append({
                "text": text,
                "is_tag": is_tag,
                "n_word_tokens": len(word_rows),
                "coverage": float((row_max[word_rows] > 0.1).mean()) if word_rows else None,
                "mean_peak": float(row_max[word_rows].mean()) if word_rows else None,
                "path_conf": float(pe.mean()) if pe.size else None,
                "path_frames": int(len(np.unique(path[on_path, 1]))) if on_path.any() else 0,
                "start_s": round(min(s[0] for s in st), 3),
                "end_s": round(max(s[1] for s in st), 3),
                "consensus_peak": float(energy_ts[word_rows].max(axis=1).mean()) if word_rows else None,
            })
        lyric_lines = [l for l in out_lines if not l["is_tag"]]
        t3 = time.perf_counter()

        report = {
            "dit_score": results["dit"]["lyrics_score"],
            "lm_score": results["lm"]["lyrics_score"],
            "dit_components": results["dit"],
            "lm_components": results["lm"],
            "line_coverage_mean": float(np.mean([l["coverage"] for l in lyric_lines])) if lyric_lines else None,
            "lines": out_lines,
            "meta": {
                "layers_config": {str(k): v for k, v in cfg.items()},
                "inference_steps": inference_steps, "t_last": t_last, "noise_seed": int(noise_seed),
                "n_lyric_tokens": len(pure_ids), "start_idx": start_idx, "end_idx": end_idx,
                "header_match": header_ok, "frames": int(frames), "enc_len": int(enc_len),
                "total_seconds": total_seconds, "dtype": str(dtype),
                "forward_s": round(t2 - t1, 4), "scoring_s": round(t3 - t2, 4), "total_s": round(t3 - t0, 4),
                "peak_vram_alloc_gb": round(peak / 1e9, 3) if device.type == "cuda" else None,
                "forward_extra_vram_gb": round((peak - mem0) / 1e9, 3) if device.type == "cuda" else None,
            },
        }
        js = json.dumps(report, ensure_ascii=False)
        if save_path:
            os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
            with open(save_path, "w", encoding="utf-8") as f:
                f.write(json.dumps(report, ensure_ascii=False, indent=1))
            np.savez_compressed(os.path.splitext(save_path)[0] + "_mats.npz",
                                energy_dit=mats["dit"][1], energy_lm=mats["lm"][1],
                                heads_dit=select_heads(mats["dit"][0], cfg).numpy().astype(np.float16),
                                path_dit=mats["dit"][2], tmask=mats["dit"][3], token_ids=np.array(pure_ids),
                                decoded=np.array(decoded, dtype=object))
        return {"ui": {"text": [js]}, "result": (js, float(report["dit_score"]))}


NODE_CLASS_MAPPINGS = {"AceStepLyricCoverage": AceStepLyricCoverage}
NODE_DISPLAY_NAME_MAPPINGS = {"AceStepLyricCoverage": "ACE-Step 1.5 Lyric Coverage (AAS)"}
