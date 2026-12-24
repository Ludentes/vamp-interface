"""Cross-attention: share of attention against share of the ANSWER that comes from caption rows (contents are not normalised)."""
from common import *
print({k:(tuple(v.shape)) for k,v in list(T["val_norm"].items())[:1]},{k:(tuple(v.shape)) for k,v in list(T["xattn_full"].items())[:1]})
g=lambda n:F.get_tensor("model.diffusion_model.decoder."+n).float()
M=T["memory_raw"][0].float(); m=M@g("condition_embedder.weight").T+g("condition_embedder.bias"); m2=T["memory"][0].float(); print("memory check",float(torch.cosine_similarity(m.flatten(),m2.flatten(),0)))
print("length after condition_embedder: lyric %.1f timbre %.1f caption %.1f"%(m[:269].norm(dim=-1).median(),m[269].norm(),m[270:].norm(dim=-1).median()))
for l in range(24):
    W=T["xattn_full"][l].float(); v=(m@g(f"layers.{l}.cross_attn.v_proj.weight").T).view(356,8,128).permute(1,0,2).repeat_interleave(2,0); O=g(f"layers.{l}.cross_attn.o_proj.weight"); k=(m@g(f"layers.{l}.cross_attn.k_proj.weight").T).view(356,8,128)
    ans=lambda a,b:(W[:,:,a:b]@v[:,a:b]).permute(1,0,2).reshape(W.shape[1],2048)@O.T
    f,ly,c=ans(0,356),ans(0,269),ans(270,356)
    print("layer %2d attention on caption %.3f | content size lyric %.2f caption %.2f | key size before norm lyric %.1f caption %.1f | answer size: all %.1f lyric part %.1f caption part %.1f"%(l,W[:,:,270:].sum(-1).mean(),v[:,:269].norm(dim=-1).median(),v[:,270:].norm(dim=-1).median(),k[:269].norm(dim=-1).median(),k[270:].norm(dim=-1).median(),f.norm(dim=-1).median(),ly.norm(dim=-1).median(),c.norm(dim=-1).median()))
