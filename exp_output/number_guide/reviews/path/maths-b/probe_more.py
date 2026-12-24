"""Stress marks by layer (first 20, as the chapter, and all 40); same-length change of a far word; caption share of the answer inside the reading heads; real local size of the 1 % step; hint locality on one code path."""
from common import *
from transformers import Qwen2Tokenizer
torch.set_num_threads(16)
t=Qwen2Tokenizer.from_pretrained(C+"/comfy/text_encoders/qwen25_tokenizer"); E=F.get_tensor("text_encoders.qwen3_06b.transformer.model.embed_tokens.weight")
le=load(A.AceStepLyricEncoder(1024,2048,8,16,8,128,6144,**kw),"encoder.lyric_encoder"); ids=list(T["ids_lyrics"]); S=T["str_lyrics"]; H=[]
for l in le.layers: l.register_forward_hook(lambda m,i,o:H.append(o[0].detach()))
enc=lambda i:(H.clear(),le(E[torch.tensor(i)][None].float())[0])[1]; cos=lambda a,b:float(torch.cosine_similarity(a,b,-1))
with torch.no_grad():
    b=enc(ids); Hb=list(H); st=[i for i,x in enumerate(ids) if x==53839]; pr=lambda h,s:float(torch.stack([torch.cosine_similarity(h[i],h[j],0) for i in s for j in s if i<j]).mean())
    print("stress marks alike by layer, first 20",[round(pr(h,st[:20]),3) for h in Hb],"after final norm",round(pr(b,st[:20]),3)); print("all 40",[round(pr(h,st),3) for h in Hb],round(pr(b,st),3))
    print("first-word stress mark, output length",b[28].norm().item(),"other marks",[round(b[i].norm().item(),1) for i in st[:12]], "positions",st[:12])
    print("same length, unchanged input again",cos(enc(ids)[28],b[28]))
    for a,z,text in ((16,20," си́ние"),(16,20," ка́рты"),(220,221,","),(150,151," за")):
        n=t(text)["input_ids"]; new=ids[:a]+n+ids[z:]; q=enc(new); o=len(n)-(z-a) if a<26 else 0; Hq=list(H); print("replace",S[a:z],"by",text,"shift",o,"фл э ´ шки:",[round(cos(b[26+k],q[26+k+o]),3) for k in range(4)],"| ´ length",round(q[28+o].norm().item(),2),"| ´ by layer",[round(cos(x[28],y[28+o]),2) for x,y in zip(Hb,Hq)])
    g=lambda n:F.get_tensor("model.diffusion_model.decoder."+n).float(); m=T["memory"][0].float()
    for l in range(2,7):
        W=T["xattn_full"][l].float(); v=(m@g(f"layers.{l}.cross_attn.v_proj.weight").T).view(356,8,128).permute(1,0,2).repeat_interleave(2,0); a=W@v; hn=T["head_out_norm"][l]; c=W[:,:,270:]@v[:,270:]; ly=W[:,:,:269]@v[:,:269]
        print("layer",l,"check against trace head_out_norm",round(float(torch.corrcoef(torch.stack([a.norm(dim=-1).mean(1),hn.float().flatten()]))[0,1]),3)); print("   heads: caption attention",[round(x,3) for x in W[:,:,270:].sum(-1).mean(1).tolist()]); print("   heads: caption answer / lyric answer size",[round(x,2) for x in (c.norm(dim=-1).median(1).values/ly.norm(dim=-1).median(1).values).tolist()])
        O=g(f"layers.{l}.cross_attn.o_proj.weight"); full=lambda x:x.permute(1,0,2).reshape(820,2048)@O.T; cc,ll=full(c),full(ly); print("   caption part: share of its energy that is the same at every moment %.2f; lyric part %.2f; cos(caption part, lyric part) %.2f"%(cc.mean(0).norm()**2/(cc**2).sum(1).mean(),ll.mean(0).norm()**2/(ll**2).sum(1).mean(),torch.cosine_similarity(cc,ll,-1).median()))
    x=T["final_latent"][0].float(); a,b5=x[:,85:131].norm(),x[:,105:110].norm(); print("latent size 46 frames %.1f, five frames %.1f; 1%% step puts %.3f into the five frames = %.1f %% of them"%(a,b5,.01*a*.9477**.5,100*.01*a*.9477**.5/b5))
    tk,de=tok(),detok(); q=authors(tk); i=q(tk.attention_pooler(tk.audio_acoustic_proj(T["guide_latent"].float().movedim(-1,-2).view(1,-1,5,64))))[1].flatten(); f=lambda j:de(q.get_output_from_indices(j[None,:,None].long()))[0]; j=i.clone(); j[21]-=1; print("frames that move when code 21 changes",torch.where((f(j)-f(i)).abs().amax(1)>0)[0].tolist())
