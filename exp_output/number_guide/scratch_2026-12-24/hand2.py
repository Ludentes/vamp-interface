import torch,json; torch.set_printoptions(precision=3,sci_mode=False,linewidth=190)
T=torch.load("exp_output/number_guide/chiA_s6/trace.pt",weights_only=False); a,b=T["token_span"]; s=T["str_lyrics"]; N=s+["<timbre>"]+T["str_qwen3_06b"]
H=T["steps"][0]["hand"][(3,10)]
for j in range(a,b): w=H["w"][j-a]; i=w.topk(4).indices.tolist(); print(j,round(j*.08,2),[(k,N[k],round(float(w[k]),3)) for k in i])
j=54; q=H["q"][j-a]; K=H["k"]; sc=K@q/128**.5; w=torch.softmax(sc,0); print("tok",j,"check",float((w-H["w"][j-a]).abs().max()),"q",q[:8],q.norm()); 
for i in w.topk(6).indices.tolist(): print(i,N[i],"dot",round(float(K[i]@q),2),"score",round(float(sc[i]),3),"exp",round(float(sc[i].exp()),1),"w",round(float(w[i]),4),"k",K[i,:8],"v",H["val"][i,:4])
print("sum exp",float(sc.exp().sum()),"out",H["out"][j-a][:4]); pr=(q*K[27]); print("largest products q*k27",[(int(c),round(float(q[c]),2),round(float(K[27,c]),2),round(float(pr[c]),2)) for c in pr.topk(6).indices])
for l,h in((2,4),(3,10)): v=T["val_norm"][l][h].float(); print("value length L%dH%d token28 %.2f median %.2f; head output %.2f"%(l,h,v[28],v.median(),T["head_out_norm"][l][h]))
hd=json.load(open("exp_output/number_guide/chiA_s6/heads.json"))["heads"]; rel=[]; 
for r in hd:
    if r["stare_token"]==28: v=T["val_norm"][r["layer"]][r["head"]].float(); rel.append(float(v[28]/v.median()))
rel=torch.tensor(rel); print("sink value length / median over",len(rel),"heads: median",rel.median(),"quartiles",rel.quantile(.25),rel.quantile(.75))
print("sink-head outputs mean",sum(float(T["head_out_norm"][r["layer"]][r["head"]]) for r in hd if r["stare_token"]==28)/len(rel), "followers",[(r["layer"],r["head"],round(float(T["head_out_norm"][r["layer"]][r["head"]]),2)) for r in hd if r["right_word"]>.85])
f0=int(3.97*25)//5; print("codes",f0); print(T["fsq_digits"][0,f0:f0+8]); print(T["fsq_in"][0,f0+2],T["fsq_code"][0,f0+2])
fr=108; print("frame",fr,"guide z",T["guide_latent"][0,:6,fr]); 
for k,S in enumerate(T["steps"]):
    x,v=S["x"][0],S["v"][0]; print(k,S["t"],x[fr,:4],v[fr,:4],"cos v,prev",None if k==0 else round(float(torch.cosine_similarity(v.flatten(),T["steps"][k-1]["v"][0].flatten(),0)),3))
print("final",T["final_latent"][0,:4,fr]); M=T["steps"][0]["mod"]; print("mod",M[:,:3], M.pow(2).mean(1).sqrt())
