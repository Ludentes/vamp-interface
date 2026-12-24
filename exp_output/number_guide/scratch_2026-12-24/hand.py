import torch; torch.set_printoptions(precision=3,sci_mode=False,linewidth=180)
T=torch.load("exp_output/number_guide/chiA_s6/trace.pt",weights_only=False); a,b=T["token_span"]; s=T["str_lyrics"]
H=T["steps"][0]["hand"]; j=76-a; q=H["q"][j]; K=H["k"]; sc=K@q/128**.5; w=torch.softmax(sc,0); print("check",float((w-H["w"][j]).abs().max()))
top=w.topk(8); print("token 76 =",76*.08,"s; q[:8]",q[:8],"|q|",q.norm(),"|k|",K.norm(dim=1).mean())
for i in top.indices.tolist(): print(i,repr((s+["<timbre>"]+T["str_qwen3_06b"])[i]),"score",round(float(sc[i]),2),"w",round(float(w[i]),3),"k[:4]",K[i,:4])
print("median score",sc.median(),"sum word26-29",w[26:30].sum())
for jj in range(a,b): 
    ww=H["w"][jj-a]; i=ww.topk(3).indices.tolist(); print(jj,round(jj*.08,2),[(repr((s+["<t>"]+T["str_qwen3_06b"])[k]),round(float(ww[k]),2)) for k in i])
M=T["steps"][0]["mod"]; print("mod",M.shape,"rms",M.pow(2).mean(1).sqrt()); print(M[:,:5])
for k,S in enumerate(T["steps"]): print(k,"gate attn/mlp rms",S["mod"][2].pow(2).mean().sqrt(),S["mod"][5].pow(2).mean().sqrt())
print("template token attention share (first 11 tokens) by layer:",[round(float(w.float()[:,:,:11].sum(-1).mean()),2) for w in T["steps"][0]["xattn"]])
print("entropy-ish: words correct? layer2 head4 full-song monotone check"); F=T["xattn_full"][2][4].float(); print(F.shape, F[:,11:267].argmax(1)[70:130]+11)
