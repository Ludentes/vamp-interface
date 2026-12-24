"""How much does a lyric token change with its neighbours? The chapter changed the word TWO places before; here also the word directly before and after."""
from common import *
from transformers import Qwen2Tokenizer
torch.set_num_threads(16)
t=Qwen2Tokenizer.from_pretrained(C+"/comfy/text_encoders/qwen25_tokenizer")
E=F.get_tensor("text_encoders.qwen3_06b.transformer.model.embed_tokens.weight")
le=load(A.AceStepLyricEncoder(1024,2048,8,16,8,128,6144,**kw),"encoder.lyric_encoder")
ids=list(T["ids_lyrics"]); S=T["str_lyrics"]; print("".join(S)[:260].replace("\n","|")); print(ids[-2:],S[-2:])
enc=lambda i: le(E[torch.tensor(i)][None].float())[0]
cos=lambda a,b: float(torch.cosine_similarity(a,b,-1))
with torch.no_grad():
    b=enc(ids); print("check against trace memory",cos(b.flatten(),T["memory_raw"][0,:269].float().flatten()))
    w=26; prev=range(21,26); print("tokens 16-30",S[16:31])
    def sub(a,z,text): n=t(text)["input_ids"]; return ids[:a]+n+ids[z:],len(n)-(z-a)
    for name,(a,z,text) in {"two words before (chapter's test) пу́льты->но́ты":(16,20," но́ты"),"directly before бро́сьте->возьми́те":(21,26," возьми́те"),"directly before бро́сьте->си́ние":(21,26," си́ние"),"directly before, no word at all":(21,26,""),"directly after: next line's first word removed":(31,32,""),"word alone before+after changed":(21,26," нет")}.items():
        n,s=sub(a,z,text); q=enc(n); o=0 if a>w else s
        print(name,"| фл %.3f э %.3f stress %.3f шки %.3f"%tuple(cos(b[w+k],q[w+k+o]) for k in range(4)))
    # nothing but the word
    hdr=ids[:w-15]; q=enc(ids[:11]+ids[26:30]+ids[-2:]); print("only this word in the song",[round(cos(b[26+k],q[11+k]),3) for k in range(4)])
    # baseline: how alike are different tokens?
    c=torch.nn.functional.normalize(b,dim=-1); g=c@c.T; g.fill_diagonal_(float('nan')); print("two random lyric tokens: median cos",g.nanmedian().item())
    # drop the stress mark in this word only
    q=enc(ids[:28]+ids[29:]); print("this word's stress mark removed: фл %.3f э %.3f шки %.3f"%(cos(b[26],q[26]),cos(b[27],q[27]),cos(b[29],q[28])))
    reps={}
    for i,x in enumerate(ids): reps.setdefault(x,[]).append(i)
    r=[(S[v[0]],len(v),round(float(torch.stack([torch.cosine_similarity(b[i],b[j],0) for i in v for j in v if i<j]).mean()),3)) for v in reps.values() if len(v)>=3]; print("copies of one token at the end",sorted(r,key=lambda x:x[2]))
