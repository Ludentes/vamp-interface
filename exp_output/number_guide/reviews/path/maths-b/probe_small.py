"""Neighbours of the two « фл»; the stress-mark row against the trace; where lyric answer mass sits; caption after exchange."""
from common import *
S=T["str_lyrics"]; print("first ","".join(S[14:40]).replace("\n","|")); print("second","".join(S[202:228]).replace("\n","|"))
M=T["memory_raw"][0].float(); print("stress mark row 28 in the trace: length",M[28].norm().item(),"others",[round(M[i].norm().item(),1) for i,x in enumerate(T["ids_lyrics"]) if x==53839][:12])
W=T["xattn_full"]; print("attention on row 28 / all lyric, layers 2-6",[round(float(W[l][:,:,28].float().mean()),3) for l in range(2,7)])
seven=[(3,10),(5,9)]; print("two named reading heads: caption attention",[round(float(W[l][h][:,270:].float().sum(-1).mean()),4) for l,h in seven])
import json; H=json.load(open("/home/newub/w/vamp-interface/exp_output/number_guide/chiA_s6/heads.json"))["heads"]; it=(H.items() if isinstance(H,dict) else enumerate(H)); L=[(k,v) for k,v in it]; print(L[0]); 
top=sorted(L,key=lambda x:-x[1].get("follow",0))[:9]; g=lambda n:F.get_tensor("model.diffusion_model.decoder."+n).float(); m=T["memory"][0].float()
for k,v in top:
    l,h=(v["layer"],v["head"]) if "layer" in v else map(int,str(k).replace("L","").replace("H"," ").replace(","," ").split())
    val=(m@g(f"layers.{l}.cross_attn.v_proj.weight").T).view(356,8,128)[:,h//2]; w=W[l][h].float(); print(l,h,"follow",round(v["follow"],3),"caption attention %.4f"%w[:,270:].sum(-1).mean(),"caption/lyric answer %.2f"%((w[:,270:]@val[270:]).norm(dim=-1).median()/(w[:,:269]@val[:269]).norm(dim=-1).median()))
