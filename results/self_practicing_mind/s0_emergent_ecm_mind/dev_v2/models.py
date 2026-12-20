import torch as t
import numpy as np
from envs_3d import objective
ARMS=['S0-BioDNA','S0-ProtoMoE','S0-Dissolved','Online-Adam','Static-RMA','No-Imagination']
class Fabric:
    def __init__(self,j,d,n,l,seed):
        self.j,self.d,self.n,self.l=j,d,n,l
        self.size=2*(d+n)+2*l+1
        t.manual_seed(seed)
        w=t.randn(128,self.size+n+d+1)*.12
        w[:,self.size:]*=.15
        self.w=w.requires_grad_()
        self.m=t.zeros_like(w)
        self.v=t.zeros_like(w)
        self.c=t.full_like(w,.1)
        self.s=t.where(t.arange(128)%5==0,.85,.05)
        self.proto=t.zeros(8,d+n)
        self.count=t.zeros(8)
        self.k=1
        self.wall=0
        self.adam=t.optim.AdamW([self.w],lr=.001) if j in (3,4) else None
        self.buf=[]
        self.e=0.
        self.awake=False
        self.clock=0
    def route(self,h):
        return (h[:,None,:]-self.proto[:self.k]).square().mean(2)
    def recruit(self,h):
        dist,i=self.route(h).min(1)
        i=int(i)
        if self.count[0] and self.k<8 and (dist.item()>.043 or self.wall>=4):
            i=self.k
            self.k+=1
            self.wall=0
        self.count[i]+=1
        self.proto[i]+=(h[0]-self.proto[i])/self.count[i]
    def forward(self,x,p,g,h,fixed=False):
        w=self.w.detach() if fixed else self.w
        z=t.cat([x,p,g,g-x[:,:self.l],h,t.ones_like(g[:,:1])],1)
        a=(z@w[:,:self.size].T).tanh()
        if self.j==1:
            i=self.route(h).argmin(1)
            a=a.reshape(-1,8,16)[t.arange(len(a)),i]
            return 2*t.bmm(a[:,None],w[:,self.size:].reshape(8,16,-1)[i]).squeeze(1)
        if self.j not in (3,4):
            u=a.reshape(-1,16,8)
            a=(u*(3*u.abs()).softmax(2)*8).flatten(1)*self.s*1.8
        return a@w[:,self.size:]
    def act(self,x,p,g,h):
        y=self.forward(x,p,g,h)
        return y[:,:self.n].tanh(),x+y[:,self.n:-1]
    def observe(self,x,p,g,h,a,x1,h1,cost,pred,noise,frozen):
        mse=float((x1-pred).square().mean())
        self.e=.94*self.e+.06*(cost+2*mse**.5)
        self.awake=False
        if frozen:return mse
        self.buf.append((x,p,g,h,a,x1,h1,t.tensor([cost],dtype=t.float32),noise))
        if len(self.buf)>320:self.buf.pop(0)
        if self.e<.26 and mse<.006 and (self.j in (2,3,4) or self.c.mean()>.53):return mse
        self.clock+=1
        if self.clock%6==0:
            self.awake=True
            if self.j==1:self.recruit(h)
            self.learn(*[t.cat(v) for v in zip(*(self.buf[i] for i in t.randint(len(self.buf),(32,)).tolist()))])
        return mse
    def learn(self,x,p,g,h,a,b,h1,cost,noise):
        y=self.forward(x,p,g,h)
        err=(x+y[:,self.n:-1]-b).square().mean(1)
        td=cost+.94*self.forward(b,a,g,h1,True)[:,-1]-y[:,-1]
        if self.j==5:
            policy=(td.detach()*((y[:,:self.n].tanh()-a+noise)*noise).sum(1)).mean()
        else:
            state=x
            total=0
            for k in range(6):
                action=self.forward(state,p,g,h)[:,:self.n].tanh()
                state=(state+self.forward(state,p,g,h,True)[:,self.n:-1]).clamp(-3,3)
                h=.8*h+.2*t.cat([state,action],1)
                p=action
                total=total+.94**k*objective(state,g,self.n)
            total=total+.10*.94**6*self.forward(state,p,g,h,True)[:,-1]
            policy=(total*(-30*err.detach()).exp()).mean()/6
        loss=10*err.mean()+.002*td.square().mean()+.3*policy+.015*y[:,:self.n].square().mean()
        loss.backward()
        self.update()
        self.w.grad=None
    @t.no_grad()
    def update(self):
        if self.adam:
            self.adam.step()
            return
        grad=self.w.grad
        self.m.lerp_(grad,.1)
        self.v.lerp_((grad-self.m).square(),.08)
        snr=(self.m.square()/(self.v+1e-10)).clamp_max(4)
        if self.j!=2:
            self.c.add_((1-self.c-2*snr*self.c)/65).clamp_(.1,1)
        self.w.addcdiv_(self.m,self.c*(self.v.sqrt()+1e-5),value=-.00046)
        signal=snr.mean(1)
        self.s.add_((signal*(1-self.s)-.035*self.s)/28).clamp_(0,1)
        if self.j==1:
            self.wall=self.wall+1 if ((signal>.24)&(self.c.mean(1)>.65)).any() else 0
