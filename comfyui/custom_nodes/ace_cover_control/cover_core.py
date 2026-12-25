"""Model-free logic of the ACE cover-control node (no ComfyUI imports, so tests can run on CPU with stubs).

Upstream semantics mirrored (ACE-Step-1.5 @ 2e59c9d0, paths relative to the clone):
  * audio_cover_strength s: the first int(N*s) of N sampling steps use the cover condition (source = guide
    tokenized to 5 Hz FSQ codes and detokenized back to 25 Hz "LM hints", is_covers=True); the remaining steps
    use the non-cover condition (source = silence latent, is_covers=False), same lyrics and timbre reference.
    acestep/models/turbo/modeling_acestep_v15_turbo.py:2013-2034 (non-cover condition), 2091-2101 (switch).
  * cover_noise_strength c: start from renoise(src, t, noise) = t*noise + (1-t)*src at the schedule entry
    nearest to t = 1-c and skip the earlier steps. turbo.py:2050-2066, renoise 1822-1827. In ComfyUI this is
    KSamplerAdvanced(latent_image=guide, start_at_step=k, add_noise) with k from noise_start_step().
  * step mapping: nearest start sigma. Exact for euler (the sampler we use); a heun-style corrector evaluated at
    the next sigma is counted as the next step, so the last cover step's corrector already sees non-cover.
  * timbre reference: 30 s made of three 10 s segments (front / middle / back third), loop-padded if shorter;
    no reference = silence_latent[:750]. acestep/core/generation/handler/io_audio.py:117-170,
    conditioning_embed.py:47. Upstream picks segment offsets at random; we take each third's centre so runs repeat.
  * the source is tokenized after padding to a multiple of the 5-frame pool window with the silence latent
    (upstream tokenize(hidden_states, silence_latent, ...), turbo.py:1689-1692); ComfyUI's own
    AceStepAudioTokenizer.tokenize pads with zeros, so we pad first.

Deviation (recorded in exp_output/ace_cover/report.md): upstream encodes the caption a second time with the
text2music instruction ("Fill the audio semantic mask ...") for the non-cover steps. ComfyUI's text encoder
hard-codes the cover instruction, so both phases here share the caption encoding.

Shapes: ComfyUI latents are [B, 64, T] at 25 Hz; the model's packed form is [B, T, 64].
"""
from __future__ import annotations

import logging
import math
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Callable, Optional

import torch

POOL = 5            # 25 Hz -> 5 Hz
SEG = 250           # 10 s at 25 Hz
REF_FRAMES = 750    # 30 s at 25 Hz
TIMBRE_MODES = ("none", "reference", "guide")
TIMBRE_CROPS = ("3x10s", "first_30s", "full")
JITTER_MODES = ("off", "seeded")
ROUNDINGS = ("comfyui", "authors")
log = logging.getLogger("ace_cover_control")


# ------------------------------------------------------------------ encoder jitter
@contextmanager
def encoder_jitter(ae, mode: str, seed: int):
    """Make the audio encoder repeatable while the block runs. ComfyUI's encoder returns mean + random noise and never
    seeds it (comfy/ldm/audio/autoencoder.py vae_sample), so the same take seed gives a slightly different take.
    off = return the mean; seeded = keep the noise but draw it from `seed`. The model and the global random state
    are put back afterwards."""
    if mode not in JITTER_MODES:
        raise ValueError(f"jitter {mode!r} not in {JITTER_MODES}")
    if not hasattr(ae, "sample_latent"):
        raise ValueError(f"cannot control the jitter of {type(ae).__name__}: it has no sample_latent switch")
    before = ae.sample_latent
    try:
        ae.sample_latent = mode == "seeded"
        with torch.random.fork_rng(enabled=mode == "seeded"):
            if mode == "seeded":
                torch.manual_seed(seed)
            yield
    finally:
        ae.sample_latent = before


# ------------------------------------------------------------------ rounding of the guide's codes
@contextmanager
def code_rounding(tokenizer, mode: str):
    """How the guide's numbers become codes while the block runs. comfyui = ComfyUI's own way, untouched: after the
    soft tanh a second tanh, so the outer levels never appear. authors = clip to -1...1 instead, the rule of ACE's
    authors (symmetry-preserving bound of arXiv:2411.19842 with a hard clamp). The tokenizer is put back afterwards.
    Measured: exp_output/pipeline_runs/2026-12-25-rounding-many-songs/README.md."""
    if mode not in ROUNDINGS:
        raise ValueError(f"rounding {mode!r} not in {ROUNDINGS}")
    if mode == "comfyui":
        yield
        return
    layers = tokenizer.quantizer.layers
    if len(layers) != 1:
        raise ValueError(f"rounding=authors expects one quantizer, not {len(layers)} layers")
    q = layers[0]

    def bound(z):
        n = q._levels.to(z) - 1
        return 2 / n * (n * (z.clamp(-1, 1) + 1) / 2 + .5).floor() - 1

    q.bound = bound
    try:
        yield
    finally:
        del q.bound


# ------------------------------------------------------------------ schedule
def step_index(sigma: float, sample_sigmas) -> int:
    """Index of the sampling step whose start sigma is nearest to `sigma` (last entry, sigma=0, excluded)."""
    s = torch.as_tensor(sample_sigmas, dtype=torch.float64).flatten()[:-1]
    if s.numel() == 0:
        return 0
    return int(torch.argmin((s - float(sigma)).abs()).item())


def cover_steps(num_steps: int, strength: float) -> int:
    """Upstream: cover_steps = int(num_steps * audio_cover_strength)."""
    return int(num_steps * float(strength))


def cover_active(sigma: float, sample_sigmas, strength: float) -> bool:
    n = len(torch.as_tensor(sample_sigmas).flatten()) - 1
    return step_index(sigma, sample_sigmas) < cover_steps(n, strength)


def noise_start_step(sigmas, cover_noise_strength: float) -> int:
    """Step at which to start from the noised guide: the sigma nearest to 1 - c (0 means start from pure noise).
    Upstream picks the nearest t in its schedule and truncates the schedule there."""
    if cover_noise_strength <= 0.0:
        return 0
    s = [round(float(x), 6) for x in torch.as_tensor(sigmas, dtype=torch.float64).flatten()[:-1]]
    target = round(1.0 - float(cover_noise_strength), 6)
    return min(range(len(s)), key=lambda i: (round(abs(s[i] - target), 6), i))


# ------------------------------------------------------------------ latents
def pad_with(latent: torch.Tensor, length: int, filler: torch.Tensor) -> torch.Tensor:
    """Crop or pad [B,64,T] to `length` frames along T, padding with `filler` [1,64,>=length]."""
    t = latent.shape[-1]
    if t >= length:
        return latent[..., :length]
    fill = filler[..., t:length].to(latent).expand(latent.shape[0], -1, -1)
    return torch.cat([latent, fill], dim=-1)


def timbre_latent(ref: Optional[torch.Tensor], crop: str, silence: torch.Tensor) -> torch.Tensor:
    """[1,64,T] reference -> [1,64,750]; None -> silence[:750] (upstream's no-reference timbre)."""
    if crop not in TIMBRE_CROPS:
        raise ValueError(f"timbre crop {crop!r} not in {TIMBRE_CROPS}")
    if ref is None:
        return silence[..., :REF_FRAMES].clone()
    ref = ref[:1]
    t = ref.shape[-1]
    if t == 0:
        raise ValueError("empty timbre reference")
    if crop == "full":
        return ref.clone()
    if t < REF_FRAMES:  # loop-pad, as upstream does with the waveform
        ref = ref.repeat(1, 1, math.ceil(REF_FRAMES / t))
        t = ref.shape[-1]
    if crop == "first_30s":
        return ref[..., :REF_FRAMES].clone()
    third = t // 3
    segs = []
    for k in range(3):
        lo = k * third
        span = (t - lo) if k == 2 else third
        start = lo + max(0, (span - SEG) // 2)
        segs.append(ref[..., start:start + SEG])
    return torch.cat(segs, dim=-1)


# ------------------------------------------------------------------ the patched prepare_condition
@dataclass
class CoverState:
    """Per-model state shared by the sampler wrapper (sets `cover`) and the patched prepare_condition."""
    guide: torch.Tensor                       # [1,64,T_guide] guide latent (cover source)
    timbre: torch.Tensor                      # [1,64,750] timbre reference latent
    strength: float = 1.0
    rounding: str = "comfyui"                 # how the guide becomes codes, see code_rounding
    cover: bool = True                        # set per step by the wrapper
    log: list = field(default_factory=list)   # (step_cover_flag) per call, for tests and the run log
    _hints: dict = field(default_factory=dict)

    def hints(self, dm, length: int, silence_fn: Callable, device, dtype) -> torch.Tensor:
        """Guide -> FSQ-quantized 5 Hz vectors -> 25 Hz hints [1,length,64], cached per (length, device, dtype)."""
        key = (length, str(device), str(dtype))
        if key not in self._hints:
            n = math.ceil(length / POOL) * POOL
            sil = silence_fn(n, device)
            g = pad_with(self.guide.to(device=device, dtype=dtype), n, sil.to(dtype))
            # Use the quantized vectors, as upstream prepare_condition and stock ComfyUI do. Do NOT round-trip
            # through the indices: ComfyUI's FSQ.codes_to_indices runs in the model dtype, and in bf16 the
            # index sum (up to 63999) is not exact, so get_output_from_indices(indices) decodes wrong codes
            # (measured 2026-12-20: takes lost their vocal line entirely; see exp_output/ace_cover/report.md).
            with code_rounding(dm.tokenizer, self.rounding):
                q, _ = dm.tokenizer.tokenize(g.movedim(-1, -2))
            self._hints[key] = dm.detokenizer(q)[:, :length, :]
        return self._hints[key]


def make_prepare_condition(dm, state: CoverState, silence_fn: Callable):
    """Replacement for AceStepConditionGenerationModel.prepare_condition (comfy/ldm/ace/ace_step15.py:1079-1114)
    with the same signature. Ignores the refer_audio / audio_codes / is_covers that ComfyUI's extra_conds supplied
    and uses the state's guide and timbre instead."""

    def prepare_condition(text_hidden_states, text_attention_mask, lyric_hidden_states, lyric_attention_mask,
                          refer_audio_acoustic_hidden_states_packed, refer_audio_order_mask, src_latents, chunk_masks,
                          is_covers, precomputed_lm_hints_25Hz=None, audio_codes=None):
        b, t = src_latents.shape[0], src_latents.shape[1]
        device, dtype = src_latents.device, text_hidden_states.dtype
        timbre = state.timbre.to(device=device, dtype=refer_audio_acoustic_hidden_states_packed.dtype)
        timbre = timbre.movedim(-1, -2).expand(b, -1, -1)
        order = torch.arange(b, device=device, dtype=torch.long)  # one reference per batch item (upstream order mask)
        enc_hidden, enc_mask = dm.encoder(text_hidden_states, text_attention_mask, lyric_hidden_states,
                                          lyric_attention_mask, timbre, order)
        if state.cover:
            src = state.hints(dm, t, silence_fn, device, dtype).to(src_latents.dtype).expand(b, -1, -1)
        else:
            src = silence_fn(t, device)[..., :t].movedim(-1, -2).to(src_latents.dtype).expand(b, -1, -1)
        state.log.append(bool(state.cover))
        del state.log[:-1000]
        log.info("ace_cover_control: prepare_condition cover=%s (t=%d, b=%d)", state.cover, t, b)
        context = torch.cat([src, chunk_masks.to(src.dtype)], dim=-1)
        return enc_hidden, enc_mask, context

    return prepare_condition


def make_wrapper(state: CoverState, previous=None):
    """model_function_wrapper: decide cover vs non-cover from the current sigma, then run the model."""

    def wrapper(apply_model, args):
        c = args["c"]
        sigmas = c.get("transformer_options", {}).get("sample_sigmas")
        ts = args["timestep"]
        sigma = float(ts.flatten()[0]) if torch.is_tensor(ts) else float(ts)
        state.cover = True if sigmas is None else cover_active(sigma, sigmas, state.strength)
        if previous is not None:
            return previous(apply_model, args)
        return apply_model(args["input"], args["timestep"], **c)

    return wrapper
