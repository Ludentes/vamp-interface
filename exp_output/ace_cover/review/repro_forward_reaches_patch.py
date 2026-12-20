"""Positive check: ComfyUI's real AceStepConditionGenerationModel.forward (source extracted from
comfy/ldm/ace/ace_step15.py, run on a stub `self`) calls `self.prepare_condition(...)`, which resolves to an
instance attribute set the way ModelPatcher.patch_model does it (comfy.utils.set_attr -> setattr on the module),
and the positional/keyword signature of cover_core.make_prepare_condition's function matches that call.
Also checks the decoder receives our context (guide hints | chunk mask) and that the encoder got our timbre.
Run: uv run --no-project --with torch python exp_output/ace_cover/review/repro_forward_reaches_patch.py
"""
import ast
import importlib.util
import sys
import textwrap
import types
from pathlib import Path

import torch

SRC = Path("/home/newub/w/ComfyUI/comfy/ldm/ace/ace_step15.py").read_text()
fwd_src = None
for node in ast.walk(ast.parse(SRC)):
    if isinstance(node, ast.ClassDef) and node.name == "AceStepConditionGenerationModel":
        for f in node.body:
            if isinstance(f, ast.FunctionDef) and f.name == "forward":
                fwd_src = textwrap.dedent(ast.get_source_segment(SRC, f))
ns = {"torch": torch}
exec(fwd_src, ns)
forward = ns["forward"]

REPO = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("cc", REPO / "comfyui/custom_nodes/ace_cover_control/cover_core.py")
cc = importlib.util.module_from_spec(spec); sys.modules["cc"] = cc; spec.loader.exec_module(cc)


class Dm:  # stands in for the diffusion model instance
    def prepare_condition(self, *a, **k):
        raise AssertionError("class method reached: object patch NOT effective")

    def encoder(self, text, tm, lyr, lm, refer, order):
        self.refer = refer
        return torch.zeros(text.shape[0], 2, 8), torch.ones(text.shape[0], 2)

    def decoder(self, **kw):
        self.ctx = kw["context_latents"]
        return kw["hidden_states"]


dm = Dm()
tok = types.SimpleNamespace(tokenize=lambda x: (None, x.view(x.shape[0], -1, 5, 64).mean((2, 3)).long()),
                            quantizer=types.SimpleNamespace(
                                get_output_from_indices=lambda i, dtype=None: i.float().unsqueeze(-1).repeat(1, 1, 8)))
dm.tokenizer = tok
dm.detokenizer = lambda q: q[..., :1].repeat_interleave(5, 1).repeat(1, 1, 64) + 100
st = cc.CoverState(guide=torch.full((1, 64, 50), 3.0), timbre=torch.full((1, 64, 750), 4.0))
setattr(dm, "prepare_condition", cc.make_prepare_condition(dm, st, lambda n, d: torch.zeros(1, 64, n)))

x = torch.zeros(1, 64, 50)  # ComfyUI latent [B,64,T]
out = forward(dm, x, torch.tensor([1.0]), torch.zeros(1, 5, 16), lyric_embed=torch.zeros(1, 7, 16),
              refer_audio=torch.full((1, 64, 50), -9.0), audio_codes=None, is_covers=False,
              transformer_options={}, control=None)
assert st.log == [True]
assert dm.ctx.shape == (1, 50, 128) and torch.all(dm.ctx[..., :64] == 103.0) and torch.all(dm.ctx[..., 64:] == 1)
assert dm.refer.shape == (1, 750, 64) and torch.all(dm.refer == 4.0)
print("OK: forward reached the instance-attribute patch; context = guide hints, timbre = ours (not refer_audio)")
