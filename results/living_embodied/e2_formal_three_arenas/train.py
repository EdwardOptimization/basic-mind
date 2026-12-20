"""Healthy Hex12 only. No historical weights, damage or controller imports."""
import numpy as np,torch as t,torch.nn as nn,ctypes as c,time
t.manual_seed(1);t.set_num_threads(1);t.backends.cuda.matmul.allow_tf32=True
sim=c.CDLL('./train.so')
def ptr(a):return c.c_void_p(a.ctypes.data)
def mlp(i,o):
 return nn.Sequential(nn.Linear(i,128),nn.Tanh(),nn.Linear(128,128),nn.Tanh(),nn.Linear(128,o))
B,T=256,64
obs=np.empty((B,50),'f');sim.init(B,ptr(obs))
actor=mlp(50,12);critic=mlp(50,1)
with t.no_grad():actor[-1].weight.mul_(.1)
opt=t.optim.Adam([dict(params=actor.parameters(),lr=.00045),dict(params=critic.parameters(),lr=.001)],fused=True)
def tensors(a):return [x.detach().numpy() for x in a.parameters()]
def collect(sd):
 xs=np.empty((T+1,B,50),'f');zs=np.empty((T,B,12),'f');rs=np.empty((T,B,4),'f')
 with t.no_grad():
  for i in range(T):
   xs[i]=obs
   z=actor(t.from_numpy(obs))+t.randn(B,12)*sd
   zs[i]=z.numpy();u=z.tanh().numpy()
   sim.step(B,ptr(u),ptr(obs),ptr(rs[i]))
  xs[-1]=obs
 return list(map(t.from_numpy,(xs,zs,rs)))
start=time.time()
for it in range(1,321):
 sd=.52-.38*min(1,it/300)
 xs,zs,rs=collect(sd)
 with t.no_grad():
  vs=critic(xs).squeeze(-1)
  carry=0;adv=t.empty_like(vs[:-1])
  for i in reversed(range(T)):
   carry=rs[i,:,0]-vs[i]+.98*(1-rs[i,:,1])*(vs[i+1]+.95*carry)
   adv[i]=carry
  ret=(adv+vs[:-1]).flatten()
  adv=((adv-adv.mean())/(adv.std()+1e-6)).flatten()
  x=xs[:-1].flatten(0,1);z=zs.flatten(0,1)
  old=((actor(x)-z)**2).sum(1)
 for epoch in range(5):
  for j in t.randperm(B*T).split(2048):
   ratio=((old[j]-((actor(x[j])-z[j])**2).sum(1))/(2*sd**2)).exp()
   loss=-t.minimum(adv[j]*ratio,adv[j]*ratio.clamp(.8,1.2)).mean()+.5*(critic(x[j]).flatten()-ret[j]).square().mean()
   opt.zero_grad();loss.backward()
   for m in [actor,critic]:nn.utils.clip_grad_norm_(m.parameters(),1.)
   opt.step()
 if it%10==0 or it==1:
  print(it,round(time.time()-start,1),sd,rs[:,:,2].mean().item(),rs[:,:,3].sum().item(),flush=True)
  np.savez('tmp/actor.npz',*tensors(actor))
# healthy transition predictor with targets normalized by training RMS
data=[]
for sd in (0.,0.,0.,.08,.15,.24):
 xs,zs,rs=collect(sd)
 data.append(t.cat([xs[:-1],zs.tanh(),xs[1:]-xs[:-1]],-1)[rs[:,:,1]==0])
x=t.cat(data).cuda()
scale=x[:,62:].square().mean(0).sqrt().clamp_min(.01)
y=x[:,62:]/scale
pred=mlp(62,50).cuda()
opt=t.optim.Adam(pred.parameters(),lr=.003,fused=True)
for i in range(6000):
 j=t.randint(len(y)-8192,(1024,),device='cuda')
 if i in (3500,5200):opt.param_groups[0]['lr']*=.3
 loss=(pred(x[j,:62])-y[j]).square().mean()
 opt.zero_grad();loss.backward();opt.step()
with t.no_grad():err=(pred(x[-8192:,:62])-y[-8192:]).abs().mean(0).clamp_min(.08)
np.savez('raw/warm_hex12.npz',**{'actor'+str(i):v for i,v in enumerate(tensors(actor))},**{'pred'+str(i):v for i,v in enumerate(tensors(pred.cpu()))},scale=scale.cpu().numpy(),err=err.cpu().numpy())
print('done',time.time()-start,flush=True)
