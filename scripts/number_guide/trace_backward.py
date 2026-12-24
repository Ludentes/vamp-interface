"""One real training step on one real matrix, for the number guide's backward half. A demonstration: nothing is saved back.

  /home/newub/w/ComfyUI/.venv/bin/python scripts/number_guide/trace_backward.py TRACE_DIR LAYER [RANK] [ALPHA]
Runs in 32-bit: in the 16-bit arithmetic we generate with, loss changes below about 1e-4 drown in rounding (BF16=1 to see that).
The training pair is our own traced take (self-distillation): x0 = its final latent, with the same lyrics, caption and guide codes. We noise it
at t, ask the generator for the velocity, take the flow-matching loss, and send the gradient back into (1) the full lyric-query matrix
W_q of the cross-attention in LAYER and (2) LoRA factors A, B put on that matrix. Then we take one plain step on B and measure the loss again.
Writes TRACE_DIR/backward.pt and backward.json.
"""
import json, os, sys
from pathlib import Path
D = Path(sys.argv[1]).resolve(); LAY = int(sys.argv[2]); R = int(sys.argv[3]) if len(sys.argv) > 3 else 8; ALPHA = float(sys.argv[4]) if len(sys.argv) > 4 else 16
COMFY = "/home/newub/w/ComfyUI"; os.chdir(COMFY); sys.path.insert(0, COMFY); sys.argv = sys.argv[:1]
import torch, torch.nn.functional as F                # noqa: E402
from torch.utils.checkpoint import checkpoint         # noqa: E402
import nodes                                          # noqa: E402
import comfy.model_management as mm                   # noqa: E402

T = torch.load(D / "trace.pt", weights_only=False)
model, _, _ = nodes.CheckpointLoaderSimple().load_checkpoint("ace_step_1.5_turbo_aio.safetensors")
dec = model.model.diffusion_model.decoder; dev = "cuda"; bf = torch.bfloat16 if os.environ.get("BF16") else torch.float32
dec = dec.to(dev, bf)
for p in dec.parameters(): p.requires_grad_(False)
for l in dec.layers:                                  # keep only layer inputs in memory; recompute the rest on the way back
    f = l.forward; l.forward = (lambda f: lambda **kw: checkpoint(lambda: f(**kw), use_reentrant=False))(f)
x0 = T["final_latent"].movedim(-1, -2).to(dev); ctx = T["context"].to(dev, bf); mem = T["memory_raw"].to(dev, bf)
g = torch.Generator().manual_seed(0); x1 = torch.randn(x0.shape, generator=g).to(dev); q = dec.layers[LAY].cross_attn.q_proj
W = q.weight.detach().float().clone(); gA = torch.Generator().manual_seed(1)
A = (torch.randn(R, W.shape[1], generator=gA) / R).to(dev).requires_grad_(True); B = torch.zeros(W.shape[0], R, device=dev, requires_grad=True)
dW = torch.zeros_like(W, requires_grad=True); grab = {}

def lora_forward(x):                                  # y = W x  +  (alpha/r) B (A x)      [dW is only there to read the full gradient]
    base = F.linear(x, (W + dW).to(x.dtype)); up = (F.linear(F.linear(x.float(), A), B) * ALPHA / R).to(x.dtype)
    grab.setdefault("x", x.detach().float().cpu()); return base + up
q.forward = lora_forward

def loss_at(t, train=False):
    xt = (t * x1 + (1 - t) * x0).to(bf); tt = torch.tensor([t], device=dev, dtype=bf)
    v = dec(hidden_states=xt.requires_grad_(train), timestep=tt, timestep_r=tt, attention_mask=None, encoder_hidden_states=mem, encoder_attention_mask=None, context_latents=ctx)
    return F.mse_loss(v.float(), x1 - x0), v

t = 0.5; mm.soft_empty_cache(); loss, v = loss_at(t, True); v.retain_grad(); loss.backward()
gW, gA_, gB = dW.grad.clone(), A.grad.clone(), B.grad.clone(); gv = v.grad.float()
a, b = T["token_span"]; X = grab["x"][0]
out = {"take": D.name, "precision": str(bf), "loss_if_v_is_zero": float(((x1 - x0) ** 2).mean()), "x0_mean_square": float((x0 ** 2).mean()), "layer": LAY, "rank": R, "alpha": ALPHA, "t": t, "loss_before": loss.item(), "W_shape": list(W.shape), "W_frob": W.norm().item(),
       "grad_W_frob": gW.norm().item(), "grad_A_frob": gA_.norm().item(), "grad_B_frob": gB.norm().item(), "peak_gb": torch.cuda.max_memory_allocated() / 1e9,
       "check_grad_B_equals_scaled_gradW_At": float((gB - ALPHA / R * gW @ A.detach().T).norm() / gB.norm()), "check_dL_dv": float((gv - 2 * (v.detach().float() - (x1 - x0)) / v.numel()).norm() / gv.norm())}
out["grad_W_share_by_head"] = [round(float(z), 4) for z in (gW.view(16, 128, -1) ** 2).sum((1, 2)) / (gW ** 2).sum()]; s = torch.linalg.svdvals(gW); out["grad_W_top_singular"] = s[:8].tolist(); out["grad_W_energy_in_top_r"] = {k: float((s[:k] ** 2).sum() / (s ** 2).sum()) for k in (1, 4, 8, 16, 64)}
with torch.no_grad():
    for lr in (1e-4 / 1, 1, 10, 100, 1000):           # plain gradient descent on B alone (A's gradient is zero while B = 0)
        B.copy_(-lr * gB); l2 = loss_at(t)[0].item(); out.setdefault("sgd_on_B", []).append({"lr": lr, "loss": l2, "change": l2 - loss.item(), "first_order_prediction": -lr * float((gB ** 2).sum()), "rel_update_of_W": float((ALPHA / R * B @ A).norm() / W.norm())})
    m = torch.sign(gB)                                # the first Adam step is lr * sign(gradient), whatever the gradient's size
    for lr in (1e-4, 1e-3): B.copy_(-lr * m); l2 = loss_at(t)[0].item(); out.setdefault("adam_first_step", []).append({"lr": lr, "loss": l2, "change": l2 - loss.item(), "first_order_prediction": -lr * float(gB.abs().sum()), "rel_update_of_W": float((ALPHA / R * B @ A).norm() / W.norm())})
    B.zero_(); out["loss_by_t"] = {str(u): loss_at(u)[0].item() for u in (0.3, 0.5, 0.6428571, 0.75, 0.8333333, 1.0)}
torch.save({"W": W.cpu(), "grad_W": gW.cpu(), "A": A.detach().cpu(), "grad_A": gA_.cpu(), "grad_B": gB.cpu(), "x_in_word": X[a:b], "v": v.detach().float().cpu(), "x1": x1.cpu(), "x0": x0.cpu()}, D / "backward.pt")
(D / "backward.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
