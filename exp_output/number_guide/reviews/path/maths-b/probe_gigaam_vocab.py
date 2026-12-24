import gigaam,os,torch
k=torch.load(os.path.expanduser("~/.cache/gigaam/v4_ctc.ckpt"),map_location="cpu",weights_only=False,mmap=True)
sd=k.get("state_dict",k); print([(n,tuple(v.shape)) for n,v in sd.items() if "head" in n])
c=k.get("cfg"); s=str(c); i=s.find("vocab"); print(s[i-300:i+900])
