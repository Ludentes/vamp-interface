"""CPU float32 copies of ACE's tokenizer, detokenizer, lyric encoder from the checkpoint, plus the authors' real ResidualFSQ."""
import os,sys
C="/home/newub/w/ComfyUI"; os.chdir(C); sys.path.insert(0,C); sys.argv=sys.argv[:1]
import comfy.cli_args; comfy.cli_args.args.cpu=True
import torch, comfy.ops
from safetensors import safe_open
import comfy.ldm.ace.ace_step15 as A
sys.path.append("/home/newub/miniconda3/lib/python3.12/site-packages")
from vector_quantize_pytorch import ResidualFSQ
ops=comfy.ops.disable_weight_init; F=safe_open(C+"/models/checkpoints/ace_step_1.5_turbo_aio.safetensors","pt"); KS=list(F.keys()); LV=[8,8,8,5,5,5]; BASE=torch.tensor([1,8,64,512,2560,12800])
def load(m,pre):
    pre="model.diffusion_model."+pre+"."; r=m.load_state_dict({k[len(pre):]:F.get_tensor(k).float() for k in KS if k.startswith(pre)},strict=False); assert not r.missing_keys and not r.unexpected_keys,r; return m.eval()
kw=dict(dtype=torch.float32,device="cpu",operations=ops)
def tok(): return load(A.AceStepAudioTokenizer(64,2048,5,2048,LV,1,2,128,1e-6,**kw),"tokenizer")
def detok(): return load(A.AudioTokenDetokenizer(2048,5,64,2,128,**kw),"detokenizer")
def authors(tk):
    q=ResidualFSQ(dim=2048,levels=LV,num_quantizers=1).float(); q.load_state_dict(tk.quantizer.state_dict(),strict=False); assert torch.equal(q.project_in.weight,tk.quantizer.project_in.weight); return q.eval()
T=torch.load("/home/newub/w/vamp-interface/exp_output/number_guide/chiA_s6/trace.pt",weights_only=False,map_location="cpu")
