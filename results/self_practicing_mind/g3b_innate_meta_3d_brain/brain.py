import torch
from torch import nn
torch.set_num_threads(1)
class Brain(nn.Module):
 def __init__(self,fast=True):
  super().__init__()
  self.fast=fast
  self.cell=nn.Sequential(nn.Linear(9,12),nn.Tanh(),nn.Linear(12,5))
  self.body=nn.Linear(30,12)
  self.head=nn.Sequential(nn.Linear(37,32),nn.Tanh(),nn.Linear(32,2))
  self.value=nn.Sequential(nn.Linear(30,32),nn.Tanh(),nn.Linear(32,1))
  self.head[-1].weight.data.mul_(.3)
 def init(self,b,n):
  return torch.zeros(b,n,n,4),torch.zeros(b,n,2),torch.zeros(b,12)
 def forward(self,x,g,state):
  f,old,h=state
  e=x[:,:,:2]
  u=x[:,:,2:]
  n=x.size(1)
  pair=torch.cat([torch.cat([e,e-old],2).unsqueeze(2).expand(-1,-1,n,-1),u.unsqueeze(1).expand(-1,n,-1,-1),f],3)
  y=self.cell(pair)
  f=(.94*f+.06*y[:,:,:,:4].tanh())*float(self.fast)
  a=(y[:,:,:,4]+f[:,:,:,0]).softmax(1)
  msg=(a.unsqueeze(3)*torch.cat([pair[:,:,:,:2],f],3)).sum(1)
  h=.8*h+.2*self.body(torch.cat([g,h],1)).tanh()
  z=torch.cat([g,h],1)
  out=self.head(torch.cat([msg,u,z.unsqueeze(1).expand(-1,n,-1)],2))
  return out[:,:,0], .5*torch.sigmoid(out[:,:,1]), (f,e,h),self.value(z).squeeze(1)
