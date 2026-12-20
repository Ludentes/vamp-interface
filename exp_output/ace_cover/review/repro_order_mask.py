"""Repro: batch>1 timbre routing. The patched prepare_condition passes refer_audio_order_mask = zeros(B), so
ComfyUI's AceStepTimbreEncoder.unpack_timbre_embeddings puts ALL B timbre vectors in batch item 0 and leaves
items 1..B-1 with no timbre token (mask 0). Upstream (conditioning_embed.py:49/65) uses the batch index.

The two functions are extracted from ComfyUI's source text (no comfy import, no model, CPU only).
Run: uv run --no-project --with torch python exp_output/ace_cover/review/repro_order_mask.py
"""
import ast
import importlib.util
import sys
import textwrap
from pathlib import Path

import torch
import torch.nn.functional as F

SRC = Path("/home/newub/w/ComfyUI/comfy/ldm/ace/ace_step15.py").read_text()
tree = ast.parse(SRC)
ns = {"torch": torch, "F": F}
for node in ast.walk(tree):
    if isinstance(node, ast.ClassDef) and node.name == "AceStepTimbreEncoder":
        for f in node.body:
            if isinstance(f, ast.FunctionDef) and f.name == "unpack_timbre_embeddings":
                exec(textwrap.dedent(ast.get_source_segment(SRC, f)), ns)
    if isinstance(node, ast.FunctionDef) and node.name == "pack_sequences":
        exec(ast.get_source_segment(SRC, node), ns)
unpack = ns["unpack_timbre_embeddings"]

B, d = 2, 4
flat = torch.stack([torch.full((d,), 1.0), torch.full((d,), 2.0)])  # timbre vector of item 0 / item 1

emb, mask = unpack(None, flat, torch.zeros(B, dtype=torch.long))  # what the node passes
print("order=zeros  -> emb shape", tuple(emb.shape), "mask", mask.tolist())
assert mask.tolist() == [[1, 1], [0, 0]], "item 1 should have lost its timbre token"

emb2, mask2 = unpack(None, flat, torch.arange(B))  # upstream semantics
print("order=arange -> emb shape", tuple(emb2.shape), "mask", mask2.tolist())
assert mask2.tolist() == [[1], [1]] and emb2[1, 0, 0].item() == 2.0

# And confirm the node really passes zeros, via the real cover_core with a stub DM.
PKG = Path(__file__).resolve().parents[3] / "comfyui/custom_nodes/ace_cover_control/cover_core.py"
spec = importlib.util.spec_from_file_location("cc", PKG)
cc = importlib.util.module_from_spec(spec); sys.modules["cc"] = cc; spec.loader.exec_module(cc)
seen = {}


class DM:
    def encoder(self, *a):
        seen["order"] = a[-1]
        return torch.zeros(a[0].shape[0], 1, 1), torch.ones(a[0].shape[0], 1)


st = cc.CoverState(guide=torch.zeros(1, 64, 10), timbre=torch.zeros(1, 64, 750), cover=False)
prep = cc.make_prepare_condition(DM(), st, lambda n, dev: torch.zeros(1, 64, n))
prep(torch.zeros(B, 3, 8), None, torch.zeros(B, 3, 8), None, torch.zeros(B, 10, 64), None,
     torch.zeros(B, 10, 64), torch.ones(B, 10, 64), None)
print("node order mask:", seen["order"].tolist())
assert seen["order"].tolist() == [0, 0]
print("REPRODUCED: with B=2 the node routes both timbres to item 0; item 1 generates with no timbre token")
