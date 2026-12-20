import copy,hashlib,runpy
from pathlib import Path
import torch as t
import numpy as np
G=Path('/home/quyaonan/workspace/basic_mind/results/self_practicing_mind/g2_meta_local_dna')
P=G/'raw/evolved_dna.pt'
SHA='f21c8fa15d1de9545ff7f48c3431b3d1c46f22091390d07a1183a00c96620e96'
assert hashlib.sha256(P.read_bytes()).hexdigest()==SHA
DNA=t.load(P,map_location='cpu',weights_only=True)
assert DNA.numel()*DNA.element_size()==916
rule=runpy.run_path(str(G/'dna.py'))['step']

class Update:
    def __init__(self,params,dna,lr):
        self.params=list(params)
        self.lr=lr
        self.opt=None if dna else t.optim.AdamW(self.params,lr=lr)
        self.h=t.zeros(sum(p.numel() for p in self.params),3)
    def __call__(self,loss):
        for p in self.params:p.grad=None
        loss.backward()
        if self.opt:
            self.opt.step()
            return
        with t.no_grad():
            w=t.nn.utils.parameters_to_vector(self.params)
            g=t.nn.utils.parameters_to_vector([p.grad for p in self.params])
            w,self.h=rule(DNA,w,g,self.h,t.tensor(1.),self.lr)
            t.nn.utils.vector_to_parameters(w,self.params)

class Mind:
    def __init__(self,base,obs_dim,act_dim,latent_dim,dna,lr,mono=False,channels=None):
        self.base=copy.deepcopy(base).requires_grad_(False)
        self.n=obs_dim
        self.m=act_dim
        self.z=t.zeros(latent_dim)
        self.active=self.mono=mono
        self.learner=None
        self.history=[]
        self.score=0
        self.bias=t.zeros(obs_dim)
        self.channels=channels if channels is not None else slice(None)
        self.settings=dna,lr
        if mono:self.recruit()
    def recruit(self):
        self.learner=copy.deepcopy(self.base)
        self.target=copy.deepcopy(self.base)
        self.ops=[Update(m.requires_grad_(True).parameters(),*self.settings) for m in
                  [self.learner.q,self.learner.actor,self.learner.pred]]
    @t.no_grad()
    def reflex(self,x):
        model=self.learner if self.active else self.base
        return model.actor(t.cat([x,self.z]))
    def observe(self,x,u,r,y):
        with t.no_grad():
            err=y-x-self.base.pred(x)
            self.bias.lerp_(err,.25)
            signal=self.bias[self.channels].abs().max().item()
            self.score=.85*self.score+.15*signal
            if not self.mono:
                if self.learner is None and self.score>.32:self.recruit()
                if self.learner:
                    alt=(y-x-self.learner.pred(x)).square().mean()
                    self.active=bool(self.score>.16 or alt<.65*err.square().mean())
        if not self.active:return False
        self.history.append(t.cat([x,self.z,u,t.tensor([r],dtype=t.float32),y,self.z]))
        k=len(self.history)
        if k<64 or k%4:return False
        batch=t.stack([self.history[i] for i in t.randint(max(0,k-2048),k,(64,)).tolist()])
        n=self.n+len(self.z)
        X,A,R,Y=batch.split([n,self.m,1,n],1)
        b=self.learner
        with t.no_grad():
            U=(self.target.actor(Y)+.1*t.randn_like(A)).clamp(-1,1)
            T=R+.97*t.minimum(*(q(t.cat([Y,U],1)) for q in self.target.q))
        self.ops[0](sum((q(t.cat([X,A],1))-T).square().mean() for q in b.q))
        if k%8==0:
            self.ops[1](-b.q[0](t.cat([X,b.actor(X)],1)).mean())
        self.ops[2]((b.pred(X[:,:self.n])-(Y-X)[:,:self.n]).square().mean())
        with t.no_grad():
            for p,w in zip(self.target.parameters(),b.parameters()):p.lerp_(w,.01)
        return True
