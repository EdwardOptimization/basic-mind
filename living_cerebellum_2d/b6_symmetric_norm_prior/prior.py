from models import *
from soup_step import sha,Path,json
names=['B1-Orig','NormDir-Chain','SymNorm-Chain','SymNorm-Motif4']
seeds=list(range(31,36))
fork=[-1,0,1,1]
class Dir(GraphWorldModel):
    def __init__(self):
        super().__init__(fast=False)
        self.blocks=nn.ModuleList([mlp(97,40,32) for _ in range(2)])
    def forward(self,s,a,z,A):
        h=fn.silu(self.enc(cat(s,a[...,None],z)))
        d=A.mT.sum(-1,True)
        for layer in self.blocks:
            h=h+layer(cat(h,A@h,(A.mT@h)/d.clamp_min(1),(d>0).float().expand_as(h[...,:1])))
        y=self.head(h)
        return s+y[...,:8],y[...,8]

class Sym(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc=nn.Linear(17,32)
        self.msg=nn.ModuleList([nn.Linear(32,64) for _ in range(2)])
        self.blocks=nn.ModuleList([mlp(80,40,32) for _ in range(2)])
        self.head=mlp(32,32,9)
    def forward(self,s,a,z,A):
        h=fn.silu(self.enc(cat(s,a[...,None],z)))
        G=A+A.mT
        W=G/G.sum(-1,True).clamp_min(1)
        b,c=s[...,2:3],s[...,3:4]
        # unit vectors even in free rollouts
        scale=(b*b+c*c).clamp_min(1e-12).rsqrt()
        b,c=b*scale,c*scale
        co=W*(c*c.mT+b*b.mT)
        si=W*(c*b.mT-b*c.mT)
        for msg,block in zip(self.msg,self.blocks):
            # exact factored edge message: gate_i * [v_j, cos*v_j, sin*v_j]
            gate,v=msg(h).tanh().split([16,48],-1)
            u,x,y=v.chunk(3,-1)
            m=cat(W@u,co@x,si@y)*(1+gate).repeat(*([1]*(gate.ndim-1)),3)
            h=h+block(cat(h,m))
        y=self.head(h)
        return s+y[...,:8],y[...,8]

def model(k):
    return [lambda:GraphWorldModel(fast=False),Dir,Sym,Sym][k]().to(D)
def weight(seed,k):
    return B1/f'raw/{seed}_NoZ.pt' if not k else Path(f'raw/{seed}_{names[k].replace("-","")}.pt')
def read(seed,k):
    net=model(k)
    net.load_state_dict(t.load(weight(seed,k),weights_only=True,map_location=D))
    return net.eval().requires_grad_(False)
def count(net):
    assert all(p.dtype==t.float32 and t.isfinite(p).all() for p in net.parameters())
    n=sum(p.numel() for p in net.parameters())
    assert n<=16384
    return n
