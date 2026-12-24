"""CPU probe, decoder in float32: (a) loss vs step on B without bf16 grain; (b) does shortening a token make heads park on it?"""
import os,sys,json,time
os.environ['CUDA_VISIBLE_DEVICES']='';P=os.getcwd();sys.argv=[sys.argv[0],'--cpu'];os.chdir('/home/newub/w/ComfyUI');sys.path.insert(0,'.')
import torch,torch.nn.functional as F
import comfy.options;comfy.options.enable_args_parsing()
import comfy.ops
from comfy.ldm.ace.ace_step15 import AceStepDiTModel
from safetensors import safe_open
D=P+'/exp_output/number_guide/chiA_s6/';torch.set_grad_enabled(False)
f=safe_open('models/checkpoints/ace_step_1.5_turbo_aio.safetensors','pt');pre='model.diffusion_model.decoder.'
dec=AceStepDiTModel(192,2048,24,16,8,128,6144,2,64,condition_dim=2048,layer_types=['sliding_attention' if i%2==0 else 'full_attention' for i in range(24)],dtype=torch.float32,device='cpu',operations=comfy.ops.disable_weight_init)
print(dec.load_state_dict({k[len(pre):]:f.get_tensor(k).float() for k in f.keys() if k.startswith(pre)},strict=False))
T=torch.load(D+'trace.pt',weights_only=False);B=torch.load(D+'backward.pt',weights_only=False)
x0,x1=B['x0'].float(),B['x1'].float();ctx=T['context'];mem=T['memory_raw'];A,gB=B['A'],B['grad_B'];cap={}
def run(x,t,m=mem):
    tt=torch.tensor([t]);return dec(hidden_states=x,timestep=tt,timestep_r=tt,attention_mask=None,encoder_hidden_states=m,encoder_attention_mask=None,context_latents=ctx)
# exactness against the traced GPU step
s=T['steps'][2];t0=time.time();v=run(s['x'],s['t']);print('fwd s',time.time()-t0,'rms diff to traced bf16 v',(v-s['v']).pow(2).mean().sqrt().item(),'v rms',v.pow(2).mean().sqrt().item(),flush=True)
q=dec.layers[3].cross_attn.q_proj;W=q.weight.data.clone();xt=.5*x1+.5*x0
def L(): return F.mse_loss(run(xt,.5),x1-x0).item()
b=L();print('fp32 loss',b,flush=True)
for lr in (1,10,100,300,1000):
    q.weight.data=W+2*(-lr*gB)@A;l=L();print('sgd lr',lr,'rel',(2*lr*gB@A).norm().item()/W.norm().item(),'change',l-b,'predicted',-lr*(gB**2).sum().item(),flush=True)
for lr in (1e-4,1e-3):
    q.weight.data=W+2*(-lr*gB.sign())@A;l=L();print('adam lr',lr,'change',l-b,'predicted',-lr*gB.abs().sum().item(),flush=True)
q.weight.data=W
# (b) attention mass per token, third step
att={}
def hk(i):
    def h(md,a,kw):
        x=a[0];m=kw['encoder_hidden_states'];n=m.shape[1]
        Q=md.q_norm(md.q_proj(x).view(1,-1,16,128)).transpose(1,2);K=md.k_norm(md.k_proj(m).view(1,n,8,128)).transpose(1,2).repeat_interleave(2,1)
        att[i]=torch.softmax(Q@K.transpose(-1,-2)/128**.5,-1)[0].mean(1)
    return h
for i,l in enumerate(dec.layers): l.cross_attn.register_forward_pre_hook(hk(i),with_kwargs=True)
def go(m,name,watch):
    v2=run(s['x'],s['t'],m);a=torch.stack([att[i] for i in range(24)]);top=a.argmax(-1).flatten()
    print(name,'rel dv',round(((v2-v).norm()/v.norm()).item(),4),{w:(round(a[...,w].mean().item(),4),int((top==w).sum()),round(a[2,4,w].item(),3)) for w in watch},flush=True)
med=mem[0].norm(dim=-1).median();W_=(28,17,88,49,184)
go(mem,'baseline (mean attention, heads whose favourite, L2H4)',W_)
def sc(i,L_): m=mem.clone();m[0,i]*=L_/m[0,i].norm();return m
go(sc(28,med),'token 28 lengthened to the median',W_)
go(sc(49,.97),'token 49 (another stress mark, 15.4) shortened to 0.97',W_)
go(sc(184,.97),'token 184 (stress, 16.2) shortened to 0.97',W_)
go(sc(16,.97),'token 16 « пу» shortened to 0.97',W_+(16,))
m=mem.clone();m[0,28]=m[0,27];go(m,'token 28 replaced by a copy of token 27 «э»',W_)
bias=dec.condition_embedder.bias;print('embedder bias norm',bias.norm().item());at=dec.layers[2].cross_attn
k=lambda m:at.k_norm(at.k_proj(m).view(-1,8,128))[:,2];K=k(dec.condition_embedder(mem)[0]);kb=k(bias[None]);print('L2H4 key cos with the key of the bare bias: tok28',F.cosine_similarity(K[28:29],kb).item(),'median',F.cosine_similarity(K,kb).median().item())
