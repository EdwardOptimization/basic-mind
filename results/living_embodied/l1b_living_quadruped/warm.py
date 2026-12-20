from train_base import mlp,Net
from quad_env import Quad
import torch as t, numpy as np
from copy import deepcopy
def fit():
    t.set_num_threads(1)
    t.manual_seed(427)
    net=Net(0)
    net.load_state_dict(t.load('raw/innate_base.pt',weights_only=True))
    data=[]
    with t.no_grad():
        for k in range(160):
            q=Quad(70000+k)
            x=t.tensor(q.reset(True))+.002*t.randn(38)
            for _ in range(300):
                a=(net.actor(x)+(.05+.15*(k%2))*t.randn(8)).tanh()
                o,v,c=q.step(a.numpy())
                y=t.tensor(o)+.002*t.randn(38)
                done=o[24]<.45
                data.append((x,a,y,3*v+10*c+.3-2*(1-o[24])-.06*np.mean((a.numpy()-x[16:24].numpy())**2)-12*done,done))
                x=y
                if done:break
    X,A,Y,R,D=zip(*data)
    x,a,y=map(t.stack,(X,A,Y))
    r=t.tensor(R,dtype=t.float32)
    d=t.tensor(D)
    pred=mlp(46,38,64)
    qs=t.nn.ModuleList([mlp(46,1,64) for _ in range(2)])
    target=deepcopy(qs)
    opt=t.optim.Adam([*pred.parameters(),*qs.parameters()],lr=.002)
    with t.no_grad():
        scale=(y-x).std(0).clamp_min(.01)
        base=net.value(y).flatten()
        nxt=t.cat([y,net.actor(y).tanh()],1)
    for epoch in range(30):
        with t.no_grad():
            boot=base if epoch<8 else t.minimum(*(q(nxt) for q in target)).flatten()
            label=r+.99*(~d)*boot
        for b in t.randperm(len(x)).split(512):
            xa=t.cat([x[b],a[b]],1)
            loss=(pred(xa)-(y[b]-x[b])/scale).square().mean()+sum((q(xa).flatten()-label[b]).square().mean() for q in qs)
            opt.zero_grad()
            loss.backward()
            opt.step()
        target.load_state_dict(qs.state_dict())
    with t.no_grad():
        err=(pred(t.cat([x,a],1))-(y-x)/scale).square().mean(0).sqrt().clamp_min(.08)
    t.save(dict(actor=net.actor.state_dict(),qs=qs.state_dict(),pred=pred.state_dict(),scale=scale,err=err,n=len(x)),'raw/warm.pt')
if __name__=='__main__':fit()
