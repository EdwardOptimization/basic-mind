import torch as t, hashlib, importlib.util
from torch import nn
from pathlib import Path
from copy import deepcopy
from collections import deque
from torch.nn.utils import parameters_to_vector as flatten
G=Path('../../self_practicing_mind/g2_meta_local_dna')
P=G/'raw/evolved_dna.pt'
SHA='f21c8fa15d1de9545ff7f48c3431b3d1c46f22091390d07a1183a00c96620e96'
assert hashlib.sha256(P.read_bytes()).hexdigest()==SHA
spec=importlib.util.spec_from_file_location('dna',G/'dna.py')
dna=importlib.util.module_from_spec(spec)
spec.loader.exec_module(dna)
genes=t.load(P,map_location='cpu',weights_only=True)
assert genes.numel()*genes.element_size()==916
def mlp(i,o,h):
    return nn.Sequential(nn.Linear(i,h),nn.Tanh(),nn.Linear(h,h),nn.Tanh(),nn.Linear(h,o))
class Update:
    def __init__(self,m,lr,meta):
        self.p=list(m.parameters())
        self.lr=lr
        self.opt=None if meta else t.optim.AdamW(self.p,lr=lr)
        self.h=t.zeros(flatten(self.p).numel(),3)
    def __call__(self,loss,mod):
        g=t.autograd.grad(loss,self.p)
        with t.no_grad():
            if self.opt:
                for p,v in zip(self.p,g):p.grad=v
                self.opt.step()
            else:
                w,self.h=dna.step(genes,flatten(self.p),flatten(g),self.h,mod,self.lr)
                nn.utils.vector_to_parameters(w,self.p)
class Mind:
    def __init__(self,obs_dim,act_dim,warm,arm,lr,threshold=2.,interval=8,capacity=2048):
        self.split=arm!='Online-Adam'
        self.meta=arm=='L1b-LivingMind'
        self.actor=mlp(obs_dim,act_dim,128)
        self.q=nn.ModuleList([mlp(obs_dim+act_dim,1,64) for _ in range(2)])
        self.pred=mlp(obs_dim+act_dim,obs_dim,64)
        for k in ('actor','q','pred'):getattr(self,k).load_state_dict(warm['qs' if k=='q' else k])
        self.scale,self.err=warm['scale'],warm['err']
        self.lr,self.threshold,self.interval=lr,threshold,interval
        self.replay=deque(maxlen=capacity)
        self.scores=t.zeros(2)
        self.winner=self.count=self.updates=0
        self.awake=False
        self.active=False
        self.actor.requires_grad_(False)
        self.pred.requires_grad_(False)
        self.surprise=0.
        self.bias=t.zeros(obs_dim)
        if not self.split:self.start()
    def start(self):
        self.active=True
        self.policy=(deepcopy(self.actor) if self.split else self.actor).requires_grad_(True)
        self.model=deepcopy(self.pred).requires_grad_(True)
        self.target=deepcopy(self.q).requires_grad_(False)
        self.learn=[Update(m,self.lr*s,self.meta) for m,s in zip([self.model,self.q,self.policy],[3,3,1])]
    @t.no_grad()
    def act(self,x):
        return (self.policy if self.winner else self.actor)(x).tanh()
    def observe(self,x,a,y,r):
        recruited=False
        with t.no_grad():
            inp=t.cat((x,a))
            delta=(y-x)/self.scale
            def error(m):
                e=((m(inp)-delta)/self.err).square().clamp_max(100)
                return e.topk(max(1,len(e)//8)).values.mean()
            e=error(self.pred)
            self.bias.lerp_(((self.pred(inp)-delta)/self.err).clamp(-10,10),.04)
            self.surprise=self.bias.abs().max().item()
            self.scores[0].lerp_(e,.72)
            if self.active and self.split:
                self.scores[1].lerp_(error(self.model),.72)
                self.winner=int(self.scores[1]<self.scores[0]*.96)
            if not self.active and self.surprise>self.threshold:
                self.start()
                recruited=True
                self.winner=1
                self.scores[1]=self.scores[0]
            self.awake=self.active and self.surprise>self.threshold*.8
            if not self.awake:return recruited,False
            self.replay.append((x,a,y,t.as_tensor(r,dtype=t.float32)))
            self.count+=1
            if len(self.replay)<64 or self.count%self.interval:return recruited,False
            batch=[self.replay[i] for i in t.randint(len(self.replay),(64,)).tolist()]
            X,A,Y,R=map(t.stack,zip(*batch))
            XA=t.cat((X,A),1)
            nxt=t.cat((Y,self.policy(Y).tanh()),1)
            label=R+.99*t.minimum(*(q(nxt) for q in self.target)).flatten()
            mod=t.tensor(min(1.,self.surprise/self.threshold-0.8))
        self.learn[0]((self.model(XA)-(Y-X)/self.scale).square().mean(),mod)
        self.learn[1](sum((q(XA).flatten()-label).square().mean() for q in self.q),mod)
        u=self.policy(X).tanh()
        self.learn[2](-self.q[0](t.cat((X,u),1)).mean()+.3*(u-A).square().mean(),mod)
        with t.no_grad():
            for p,b in zip(self.target.parameters(),self.q.parameters()):p.lerp_(b,.01)
        self.updates+=1
        return recruited,True
