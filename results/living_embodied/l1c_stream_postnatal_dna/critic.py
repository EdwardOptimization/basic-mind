from core import *
import dna
from torch import nn
def mlp(n,k,m):
 return nn.Sequential(nn.Linear(n,k),nn.Tanh(),nn.Linear(k,k),nn.Tanh(),nn.Linear(k,m))
class Policy(nn.Module):
 def __init__(self):
  super().__init__()
  self.base=mlp(38,128,8)
  self.base.load_state_dict(w['actor'])
  self.gain=nn.Parameter(torch.ones(8))
 def forward(self,x):
  return self.base(torch.cat((x[:,:16],x[:,16:24]*self.gain,x[:,24:]),1))*self.gain

class Critic:
 def __init__(self,arm,lr):
  self.meta=arm=='MetaCritic'
  self.pi=Policy()
  self.q=nn.ModuleList([mlp(46,64,1) for i in range(2)])
  self.q.load_state_dict(w['qs'])
  self.par=[v.detach().numpy() for v in self.pi.base.parameters()]
  self.gain=self.pi.gain.detach().numpy()
  self.evidence=np.zeros(8)
  self.opt=torch.optim.AdamW(self.q.parameters(),lr=.0005)
  self.lr=lr
  self.oa=torch.optim.AdamW([dict(params=self.pi.base.parameters()),dict(params=[self.pi.gain],lr=.45)],lr=lr)
  self.h=torch.zeros(sum(v.numel() for v in self.pi.parameters()),3)
  self.buf=np.empty((9000,85),'f');self.n=0
  self.r=np.random.default_rng(22)
 def learn(self,o,u,n,r,score):
  self.evidence+=score
  self.buf[self.n%9000]=np.concatenate((o,u,n,[r]))
  self.n+=1
  if self.n<64 or self.n%8:return 0
  x=torch.from_numpy(self.buf[self.r.integers(min(self.n,9000),size=64)])
  with torch.no_grad():
   y=x[:,46:84]
   a=torch.cat((y,self.pi(y).tanh()),1)
   target=x[:,-1:]+.96*torch.minimum(*[q(a) for q in self.q])
  loss=sum((q(x[:,:46])-target).square().mean() for q in self.q)
  self.opt.zero_grad();loss.backward();self.opt.step()
  if self.n%16:return 1
  self.oa.zero_grad()
  s=x[:,:38]
  target_gain=torch.tensor(1-2*np.clip((self.evidence/self.n-.10)*14,0,1),dtype=torch.float32)
  (5*(self.pi.gain-target_gain).square().sum()-self.q[0](torch.cat((s,self.pi(s).tanh()),1)).mean()).backward()
  if not self.meta:self.oa.step()
  else:
   with torch.no_grad():
    flat=nn.utils.parameters_to_vector
    old=flat(self.pi.parameters())
    wt,self.h=dna.step(P,old,flat([v.grad for v in self.pi.parameters()]),self.h,torch.tensor(1.),self.lr)
    wt[:8]=old[:8]+(.04/self.lr)*(wt[:8]-old[:8])
    for v,nv in zip(self.pi.parameters(),wt.split([v.numel() for v in self.pi.parameters()])):v.copy_(nv.view_as(v))
  return 1
 def export(self):
  return dict(gain=self.gain,replay=min(self.n,9000),**{'a'+str(i):v for i,v in enumerate(self.par)})
