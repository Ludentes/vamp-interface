import torch,sys
from safetensors import safe_open
T=torch.load("/home/newub/w/vamp-interface/exp_output/number_guide/chiA_s6/trace.pt",weights_only=False,map_location="cpu")
def d(v): return tuple(v.shape) if hasattr(v,'shape') else (type(v).__name__, len(v)) if hasattr(v,'__len__') else v
for k,v in T.items(): print(k,d(v))
for k in ('steps',):
    s=T[k][0]; print({a:d(b) for a,b in s.items()}); [print(a,[d(x) for x in b][:3]) for a,b in s.items() if isinstance(b,list)]; [print(a,{x:d(y) for x,y in list(b.items())[:8]}) for a,b in s.items() if isinstance(b,dict)]
f=safe_open("/home/newub/w/ComfyUI/models/checkpoints/ace_step_1.5_turbo_aio.safetensors","pt")
ks=list(f.keys()); print(len(ks)); print([ (k,f.get_slice(k).get_shape(),f.get_slice(k).get_dtype()) for k in ks if 'quantizer' in k or 'special' in k or 'condition_embedder' in k or 'layers.3.cross' in k or 'text_projector' in k or 'embed_tokens' in k])
print(set('.'.join(k.split('.')[:4]) for k in ks if not k.startswith('text_enc') and not k.startswith('vae')))
