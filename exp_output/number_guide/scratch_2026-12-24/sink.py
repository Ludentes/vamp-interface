import torch; S="/tmp/claude-1000/s/252943243175/scratchpad/"
for d in ("/home/newub/w/vamp-interface/exp_output/number_guide/chiA_s6",S+"tr_blues",S+"tr_en"):
    T=torch.load(d+"/trace.pt",weights_only=False); N=T["str_lyrics"]+["<timbre>"]+T["str_qwen3_06b"]; from collections import Counter
    c=Counter(); 
    for l,w in T["xattn_full"].items():
        for h in range(16): c[int(w[h].float().mean(0).argmax())]+=1
    n=T["memory_raw"][0].norm(dim=1); print(d.split("/")[-1],"tokens",len(N)); [print("  favourite of",k,"heads:",i,repr("".join(N[max(0,i-4):i+3])),"encoder length %.2f, median %.2f, rank from shortest %d"%(n[i],n.median(),int((n<n[i]).sum()))) for i,k in c.most_common(4)]
    k=n.topk(6,largest=False).indices.tolist(); print("  shortest states:",[(i,N[i],round(float(n[i]),2)) for i in k])
