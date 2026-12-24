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
att={}
def hk(i):
    def h(md,a,kw):
        x=a[0];m=kw['encoder_hidden_states'];n=m.shape[1]
        Q=md.q_norm(md.q_proj(x).view(1,-1,16,128)).transpose(1,2);K=md.k_norm(md.k_proj(m).view(1,n,8,128)).transpose(1,2).repeat_interleave(2,1)
        att[i]=torch.softmax(Q@K.transpose(-1,-2)/128**.5,-1)[0].mean(1)
    return h

full={}
def hk2(i):
    g=hk(i)
    def h(md,a,kw):
        g(md,a,kw);x=a[0];m=kw['encoder_hidden_states'];n=m.shape[1]
        if i in (3,5):
            Q=md.q_norm(md.q_proj(x).view(1,-1,16,128)).transpose(1,2);K=md.k_norm(md.k_proj(m).view(1,n,8,128)).transpose(1,2).repeat_interleave(2,1);full[i]=torch.softmax(Q@K.transpose(-1,-2)/128**.5,-1)[0]
    return h
for i,l in enumerate(dec.layers): l.cross_attn.register_forward_pre_hook(hk2(i),with_kwargs=True)
names=T['str_lyrics']+['<timbre>']+T['str_qwen3_06b']
def go(m,name):
    v2=run(s['x'],s['t'],m);a=torch.stack([att[i] for i in range(24)]);top=a.argmax(-1).flatten();c=torch.bincount(top,minlength=356).topk(3)
    print(name,'rel dv',round(((v2-v).norm()/v.norm()).item(),4),'favourites',[(int(i),repr(names[i]),int(k)) for k,i in zip(*c)],'token49 mean attention',round(a[...,49].mean().item(),4),flush=True)
go(mem,'baseline');m=mem.clone();m[0,49]=0;go(m,'token 49 zeroed')
m=mem.clone();m[0,49]=mem[0,28];go(m,'token 49 replaced by a copy of token 28')
m=mem.clone();m[0,28]=mem[0,27];go(m,'token 28 replaced by token 27');m=mem.clone();m[0,28]*=mem[0].norm(dim=-1).median()/mem[0,28].norm();go(m,'token 28 lengthened')
# what steers the reading heads: the 17 % of guide in the state, or the hints? first step
H=json.load(open(D+'heads.json'));FR=[(w['tokens'],slice(int(w['start']*12.5),max(int(w['start']*12.5)+1,int(w['end']*12.5)))) for w in H['words']]
from comfy.ldm.ace.ace_step15 import get_silence_latent
s0=T['steps'][0];z=T['guide_latent'].movedim(-1,-2);eps=(s0['x']-(1-s0['t'])*z)/s0['t'];sil=get_silence_latent(1640,'cpu').movedim(-1,-2)[:,:1640];c0=ctx.clone();cs=torch.cat([sil,ctx[...,64:]],-1);z2=sil
def on():return {k:round(sum(full[k[0]][k[1],f][:,ix].sum(-1).mean().item() for ix,f in FR)/len(FR),3) for k in ((3,10),(5,9))}
for nm,x,c in (('state with guide + hints',s0['x'],c0),('state with SILENCE for guide + hints',s0['t']*eps+(1-s0['t'])*z2,c0),('state with guide + silent hints',s0['x'],cs),('neither',s0['t']*eps+(1-s0['t'])*z2,cs)):
    ctx=c;run(x,s0['t']);print(nm,'attention on the word being sung',on(),flush=True)
