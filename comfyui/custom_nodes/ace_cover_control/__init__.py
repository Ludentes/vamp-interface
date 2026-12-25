"""ACE-Step 1.5 cover control for ComfyUI: guide codes + separate timbre reference + cover strength.

Stock ComfyUI ("Set Reference Audio") sends ONE latent to both the timbre encoder and the cover source
(comfy/model_base.py:2697-2717), so the guide's timbre (a sine synth, or a synthetic singer) leaks into the
voice, and there is no cover strength. This node keeps ACE as the generator and patches the model so that:
  * the cover source is the guide, tokenized to 5 Hz FSQ codes and detokenized (melody, rhythm, structure);
  * the timbre reference is separate: none (silence; the caption sets the voice), another recording, or the
    guide itself (timbre_crop=full is closest to stock, which feeds the whole guide);
  * cover_strength = upstream audio_cover_strength: the guide condition holds for the first int(N*s) steps,
    then the model continues as text2music (silence source) with the same lyrics, caption and timbre.
cover_noise_strength (start from the noised guide) needs no patch: use KSamplerAdvanced with the guide
latent and start_at_step from cover_core.noise_start_step().

Use: TextEncodeAceStepAudio1.5 with generate_audio_codes = False (the LM is not needed; the guide is the plan),
AceStepEncodeGuide(guide) -> guide, AceStepEncodeGuide(voice) -> timbre (stock VAEEncodeAudio works too, but adds
unseeded noise, so a take cannot be repeated exactly), this node on the model, KSampler cfg 1.0.
Model-free logic and its upstream citations: cover_core.py.
"""
import logging

import comfy.ldm.ace.ace_step15 as ace15

from .cover_core import (JITTER_MODES, ROUNDINGS, TIMBRE_CROPS, TIMBRE_MODES, CoverState, encoder_jitter,
                         make_prepare_condition, make_wrapper, timbre_latent)

log = logging.getLogger("ace_cover_control")


class AceStepCoverControl:
    CATEGORY = "audio/ace"
    RETURN_TYPES = ("MODEL",)
    FUNCTION = "patch"
    DESCRIPTION = __doc__

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "guide": ("LATENT", {"tooltip": "VAEEncodeAudio of the guide (melody/structure source)."}),
                "cover_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                                             "tooltip": "Fraction of sampling steps that see the guide codes "
                                                        "(upstream audio_cover_strength)."}),
                "timbre_mode": (list(TIMBRE_MODES), {"default": "none",
                                                     "tooltip": "none = silence reference, voice from the caption; "
                                                                "reference = the timbre input; guide = the guide "
                                                                "itself (close to stock; stock feeds the whole "
                                                                "guide, use timbre_crop=full)."}),
                "timbre_crop": (list(TIMBRE_CROPS), {"default": "3x10s"}),
            },
            "optional": {
                "timbre": ("LATENT", {"tooltip": "VAEEncodeAudio of the voice reference (timbre_mode=reference)."}),
                "rounding": (list(ROUNDINGS), {"default": "comfyui", "tooltip": "How the guide becomes codes. authors = "
                                               "as ACE's authors do: more notes right, more buzz by our measure."}),
            },
        }

    def patch(self, model, guide, cover_strength, timbre_mode, timbre_crop, timbre=None, rounding="comfyui"):
        if timbre_mode not in TIMBRE_MODES:
            raise ValueError(f"timbre_mode {timbre_mode!r} not in {TIMBRE_MODES}")
        if timbre_mode == "reference" and timbre is None:
            raise ValueError("timbre_mode=reference needs the timbre input")
        if rounding not in ROUNDINGS:
            raise ValueError(f"rounding {rounding!r} not in {ROUNDINGS}")
        if not 0.0 <= float(cover_strength) <= 1.0:
            raise ValueError(f"cover_strength {cover_strength} outside [0, 1]")
        silence = ace15.get_silence_latent(max(750, guide["samples"].shape[-1]), "cpu")
        ref = {"none": None, "reference": timbre["samples"] if timbre is not None else None,
               "guide": guide["samples"]}[timbre_mode]
        state = CoverState(guide=guide["samples"][:1].float().cpu(),
                           timbre=timbre_latent(None if ref is None else ref.float().cpu(), timbre_crop, silence),
                           strength=float(cover_strength), rounding=rounding)
        m = model.clone()
        dm = m.get_model_object("diffusion_model")
        m.add_object_patch("diffusion_model.prepare_condition",
                           make_prepare_condition(dm, state, ace15.get_silence_latent))
        m.set_model_unet_function_wrapper(make_wrapper(state, m.model_options.get("model_function_wrapper")))
        log.info("ace_cover_control: guide %s frames, timbre=%s/%s, strength=%.2f, rounding=%s",
                 guide["samples"].shape[-1], timbre_mode, timbre_crop, cover_strength, rounding)
        return (m,)


class AceStepEncodeGuide:
    CATEGORY = "audio/ace"
    RETURN_TYPES = ("LATENT",)
    FUNCTION = "encode"
    DESCRIPTION = "VAEEncodeAudio with its hidden noise under control, so the same seed gives the same cover."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "audio": ("AUDIO",),
            "vae": ("VAE",),
            "jitter": (list(JITTER_MODES), {"default": "off", "tooltip": "off = the encoder's mean, no noise; seeded = "
                                            "the stock noise, but repeatable."}),
            "jitter_seed": ("INT", {"default": 0, "min": 0, "max": 0xffffffffffffffff, "tooltip": "Used by seeded only."}),
        }}

    def encode(self, audio, vae, jitter, jitter_seed):
        from comfy_extras.nodes_audio import VAEEncodeAudio
        with encoder_jitter(vae.first_stage_model, jitter, jitter_seed):
            return tuple(VAEEncodeAudio.execute(vae, audio).args)


NODE_CLASS_MAPPINGS = {"AceStepCoverControl": AceStepCoverControl, "AceStepEncodeGuide": AceStepEncodeGuide}
NODE_DISPLAY_NAME_MAPPINGS = {"AceStepCoverControl": "ACE-Step 1.5 Cover Control (guide + timbre + strength)",
                              "AceStepEncodeGuide": "ACE-Step 1.5 Encode Guide (repeatable)"}
