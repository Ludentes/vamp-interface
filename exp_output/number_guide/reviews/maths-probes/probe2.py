"""CPU probe: toy arithmetic, parameter counts, low-rank gradient structure, saturation vs gradient share."""
import torch, json, math
from safetensors import safe_open
D='exp_output/number_guide/chiA_s6/'
f=safe_open('/home/newub/w/ComfyUI/models/checkpoints/ace_step_1.5_turbo_aio.safetensors','pt'); K=list(f.keys())
n=lambda pre:sum(math.prod(f.get_slice(k).get_shape()) for k in K if k.startswith(pre))
dk=[k for k in K if '.decoder.layers.3.' in k and 'diffusion_model' in k]; root=dk[0].split('decoder.')[0]; print(root); print({x:n(root+x)/1e6 for x in ('','decoder.','encoder.','tokenizer.','detokenizer.','decoder.layers.3.','decoder.layers.3.mlp.')})
print('dtype',f.get_slice(root+'decoder.layers.3.cross_attn.q_proj.weight').get_dtype()); per=0
for k in dk:
  if '_proj.weight' in k and 'attn' in k: a,b=f.get_slice(k).get_shape(); per+=a+b
print('per rank per layer',per,'x24',per*24,'r8',per*24*8,'r64',per*24*64,'x-only 2-6 r8/r64',per//2*5*8,per//2*5*64)
# toy LoRA
W=torch.eye(2);x=torch.tensor([1.,2.]);y=torch.tensor([2.,2.]);A=torch.tensor([[.5,.5]],requires_grad=True);Bt=torch.zeros(2,1,requires_grad=True)
l=.5*((W@x+Bt@(A@x)-y)**2).sum();l.backward();print('toy',l.item(),Bt.grad.T,A.grad);Bn=-.4*Bt.grad;yn=x+Bn@(A.detach()@x);print(yn,.5*((yn-y)**2).sum().item(),Bn@A.detach())
print('softmax toy',torch.softmax(torch.tensor([4.,2.])/2**.5,0))
B=torch.load(D+'backward.pt',weights_only=False);G=B['grad_W'];U,S,V=torch.linalg.svd(G);X=B['x_in_word'];T=torch.load(D+'trace.pt',weights_only=False);m=X.mean(0)
print('right sv1 vs mean x of word tokens',abs((V[0]@m/m.norm()).item()),'mean-share of x',(m.norm()/X.norm(dim=1).mean()).item())
Q,_=torch.linalg.qr(B['A'].T);print('energy of G in row space of the random A',((G@Q)**2).sum().item()/(G**2).sum().item());print('best rank-8',(S[:8]**2).sum().item()/(S**2).sum().item())
u=U[:,0].view(16,128).norm(dim=1)**2;print('left sv1 by head',[round(z,3) for z in u.tolist()])
print('gradient share per head',[round(z,3) for z in ((G.view(16,-1)**2).sum(1)/(G**2).sum()).tolist()])
w=T['xattn_full'][3].float();print('L3 mean max share per head',[round(z,3) for z in w.max(-1).values.mean(-1).tolist()]);sens=(w*(1-w)).sum(-1).mean(-1);print('L3 sum w(1-w)',[round(z,3) for z in sens.tolist()])
gs=(G.view(16,-1)**2).sum(1).sqrt();rk=lambda x:x.argsort().argsort().float();print('spearman grad size vs 1-max',torch.corrcoef(torch.stack([rk(gs),rk(1-w.max(-1).values.mean(-1))]))[0,1].item(), 'vs sum w(1-w)',torch.corrcoef(torch.stack([rk(gs),rk(sens)]))[0,1].item())
x0,x1,v=B['x0'].float(),B['x1'].float(),B['v'];print('loss',((v-(x1-x0))**2).mean().item(),'zero-predictor',((x1-x0)**2).mean().item(), 'x0==final',torch.equal(x0[0].T,T['final_latent'][0]))
# is k/v shared by pairs
Wq=B['W'];print('W frob',Wq.norm().item(),'bf16 exact',torch.equal(Wq,Wq.bfloat16().float()))
# update size as rms vs bf16 grain
print('W rms',Wq.pow(2).mean().sqrt().item())
