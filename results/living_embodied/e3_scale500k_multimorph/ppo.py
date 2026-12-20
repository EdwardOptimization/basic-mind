import torch as t, numpy as np, ctypes as ct,time,sys
from torch import nn
t.manual_seed(1)
t.set_num_threads(1)
t.set_float32_matmul_precision('high')
B,H=256,64
lib=ct.CDLL('./birth.so')
x=np.zeros((B,32),'f');r=np.zeros((B,3),'f')
def p(a):return ct.c_void_p(a.ctypes.data)
assert lib.birth(B,p(x))==0
def net(i,h,o,g):
 a=nn.Sequential(nn.Linear(i,h),nn.Tanh(),nn.Linear(h,h),nn.Tanh(),nn.Linear(h,o))
 for k in [0,2,4]:
  nn.init.orthogonal_(a[k].weight,g if k==4 else 1.414)
  nn.init.zeros_(a[k].bias)
 return a
actor=net(32,128,6,.05);critic=net(32,128,1,1.)
dev='cuda'
ac=nn.ModuleList((actor,critic)).to(dev)
opt=t.optim.Adam(ac.parameters(),lr=.00055,fused=True)
X=t.empty(H,B,32);U=t.empty(H,B,6);A=t.empty_like(U);R=t.empty(H,B,3);V=t.empty(H+1,B);G=t.empty(H,B)
start=time.monotonic()
steps=int(sys.argv[1]) if len(sys.argv)>1 else 520
for it in range(steps):
 sd=.42-.27*min(it/(steps*.9),1.)
 ac.cpu()
 with t.no_grad():
  for k in range(H):
   X[k].copy_(t.from_numpy(x)+.006*t.randn(B,32))
   A[k]=actor(X[k]); V[k]=critic(X[k]).flatten()
   U[k]=A[k]+sd*t.randn_like(A[k])
   u=U[k].tanh().numpy()
   lib.steps(B,p(u),p(x),p(r))
   R[k].copy_(t.from_numpy(r))
  V[H]=critic(t.from_numpy(x)).flatten()
  adv=0.
  for k in reversed(range(H)):
   adv=R[k,:,0]-V[k]+.99*(1-R[k,:,1])*(V[k+1]+.95*adv)
   G[k]=adv
 ac.to(dev)
 s,a,old,ret,adv=[z.flatten(0,1).to(dev) for z in (X,U,A,G+V[:-1],(G-G.mean())/(G.std()+1.e-6))]
 for group in opt.param_groups:group['lr']=.00055*(1-.82*it/steps)
 for epoch in range(5):
  for i in t.randperm(H*B,device=dev).split(1024):
   z=s[i]
   logratio=(((old[i]-a[i])**2-(actor(z)-a[i])**2).sum(1))*(.5/sd**2)
   ratio=logratio.exp()
   loss=-t.minimum(ratio*adv[i],ratio.clamp(.8,1.2)*adv[i]).mean()+.5*(critic(z).flatten()-ret[i]).square().mean()
   opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(ac.parameters(),.7);opt.step()
 if it%10==0 or it==steps-1:
  print(it,float(R[:,:,2].mean()*1000),int(R[:,:,1].sum()),time.monotonic()-start,flush=True)
 if it%50==49 or it==steps-1:
  np.savez('tmp/birth.npz',*[v.detach().cpu().numpy() for v in actor.parameters()])
actor.cpu()
pred=net(38,64,32,.1).to(dev)
data=[]
with t.no_grad():
 for k in range(384):
  z=t.from_numpy(x.copy());u=actor(z).tanh()
  lib.steps(B,p(u.numpy()),p(x),p(r))
  data.append(t.cat([z,u,t.from_numpy(x)-z],1)[r[:,1]==0])
q=t.cat(data).to(dev);scale=q[:,38:].std(0).clamp_min(.01)
y=q[:,38:]/scale
opt=t.optim.Adam(pred.parameters(),lr=.003,fused=True)
for k in range(44):
 if k==32:opt.param_groups[0]['lr']=.0007
 for i in t.randperm(len(q),device=dev).split(1024):
  loss=(pred(q[i,:38])-y[i]).square().mean()
  opt.zero_grad();loss.backward();opt.step()
with t.no_grad():
 err=(pred(q[:,:38])-y).square().mean(0).sqrt().clamp_min(.08)
 w={f'{name}{i}':v.detach().cpu().numpy() for name,m in [('actor',actor),('pred',pred)] for i,v in enumerate(m.parameters())}
 w.update(scale=scale.cpu().numpy(),err=err.cpu().numpy())
 np.savez('raw/warm_crawler6.npz',**w)
 with open('raw/crawler.bin','wb') as f:
  for a in w.values():a.astype('<f').tofile(f)
print('done',len(q),time.monotonic()-start)
