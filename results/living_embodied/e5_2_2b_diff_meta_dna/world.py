import os, subprocess, csv, json, time
import numpy as np
import torch as t
from torch import nn
from sample import arrays,layout
from pathlib import Path
device='cuda'
def load_samples(record=False):
    file='results/trajectories.csv' if record else 'tmp/trajectories.csv'
    p=subprocess.Popen([os.environ['P'],'-B','sample.py',file],stdout=subprocess.PIPE)
    ret={}
    for n in (8,6):
        spec,x,s=arrays(n)
        for v in (x,s):assert p.stdout.readinto(v)==v.nbytes
        d=3*n+14
        assert np.array_equal(x[:,:-1,d+128+3*n:d+128+3*n+d],x[:,1:,:d])
        ret[n]=(t.tensor(spec,device=device),t.from_numpy(x).cuda(),t.from_numpy(s).cuda())
    assert p.wait()==0
    if not record:assert Path(file).read_bytes()==Path('results/trajectories.csv').read_bytes()
    print(time.ctime(),'256000 FP64 transitions verified',flush=True)
    return ret

def params(spec,n):
    broken=(spec[:,2:3]>>t.arange(n,device=device))&1
    gain=1-broken.float()-.7*(spec[:,1:2]==5)*(t.arange(n,device=device)%2)
    return t.cat((gain.float(),broken.float()),-1)
def unpack(x,n):
    return t.split(x,[3*n+14,128,n,n,n,3*n+14,1,1,1],dim=-1)
def physical(x,n):
    return t.cat([x[...,:2*n],x[...,3*n:]],-1)

class Model(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.n=n
        self.mlp=nn.Sequential(nn.Linear(5*n+14,192),nn.SiLU(),nn.Linear(192,192),nn.SiLU(),
                               nn.Linear(192,128),nn.SiLU(),nn.Linear(128,2*n+15))
        for k,w in [('mx',5*n+14),('sx',5*n+14),('my',2*n+15),('sy',2*n+15)]:
            self.register_buffer(k,t.zeros(w))
    def forward(self,x,u,dom):
        # MuJoCo executes the previous action. Insert the new command after dynamics.
        n=self.n
        z=t.cat([x,dom],-1)
        pred=self.mlp((z-self.mx)/self.sx)*self.sy+self.my
        y=physical(x,n)+pred[...,:-1]
        return t.cat([y[...,:2*n],u,y[...,2*n:]],-1),pred[...,-1:]
def member(n,k):
    m=Model(n).cuda()
    m.load_state_dict(t.load(f'raw/world{n}_{k}.pt',weights_only=True))
    return m.requires_grad_(False).eval()
def fit(n,k,spec,arr,wr):
    t.manual_seed(1001+n+k)
    m=Model(n).cuda()
    mask=spec[:,3]==0
    x,_,_,_,_,y,v,_,_=unpack(arr[mask],n)
    dom=params(spec[mask],n)[:,None].expand(-1,800,-1)
    a=t.cat([x,dom],-1).flatten(0,1)
    b=t.cat([physical(y-x,n),v],-1).flatten(0,1)
    m.mx=a.mean(0); m.sx=a.std(0).clamp_min(.02)
    m.my=b.mean(0); m.sy=b.std(0).clamp_min(.001)
    a=(a-m.mx)/m.sx; b=(b-m.my)/m.sy
    opt=t.optim.AdamW(m.parameters(),lr=.003,fused=True)
    sch=t.optim.lr_scheduler.CosineAnnealingLR(opt,60,eta_min=.00015)
    for epoch in range(60):
        loss=t.zeros(2,device=device)
        for idx in t.randperm(len(a),device=device).split(1536):
            opt.zero_grad(set_to_none=True)
            e=m.mlp(a[idx])-b[idx]
            l=nn.functional.smooth_l1_loss(e,t.zeros_like(e),beta=.5)+.2*e[:,-1].square().mean()
            l.backward()
            opt.step()
            loss+=t.stack((l.detach(),e[:,-1].detach().square().mean()))*len(idx)
        sch.step()
        met=(loss/len(a)).tolist()
        assert np.isfinite(met).all()
        wr([n,k,epoch+1,*met])
        if epoch%20==19:print(time.ctime(),n,k,epoch+1,met,flush=True)
    t.save(m.state_dict(),f'raw/world{n}_{k}.pt')

@t.no_grad()
def quality(n,spec,arr):
    idx=spec[:,3]==1
    dom=params(spec[idx],n)
    models=[member(n,k) for k in range(2)]
    x,_,_,_,u,y,v,up,_=unpack(arr[idx],n)
    out=[]
    for length in (1,20):
        z=x[:,::length].flatten(0,1)
        dd=dom.repeat_interleave(800//length,dim=0)
        for i in range(length):
            yp,vp=zip(*(m(z,u[:,i::length].flatten(0,1),dd) for m in models))
            z=sum(yp)/2
            vv=sum(vp)/2
        yy=y[:,length-1::length].flatten(0,1)
        def stat(a,b):
            a,b=a.double(),b.double()
            return 1-((a-b)**2).sum()/((a-a.mean(0))**2).sum(),(a-b).square().mean().sqrt()
        row=dict(n=n,horizon=length,tracks=len(dom),windows=len(z))
        for key,a,b in [('full',yy,z),('physical',physical(yy,n),physical(z,n)),('progress',v[:,length-1::length].flatten(0,1),vv),('up',up[:,length-1::length].flatten(0,1),z[:,3*n:3*n+1])]:
            r,e=stat(a,b);row[key+'_r2']=r.item();row[key+'_rmse']=e.item()
        print(time.ctime(),row,flush=True);out.append(row)
    return out
def main():
    assert '5080' in t.cuda.get_device_name()
    print(t.__version__,t.cuda.get_device_name(),flush=True)
    data=load_samples(True);metrics=[]
    with open('results/world_fit.csv','w') as fp:
        wr=csv.writer(fp).writerow
        wr('n member epoch loss v_standard_mse'.split())
        for n,(spec,x,_) in data.items():
            for k in (0,1):fit(n,k,spec,x,wr);fp.flush()
            metrics.extend(quality(n,spec,x))
    with open('results/world_quality.csv','w') as fp:
        w=csv.DictWriter(fp,metrics[0]);w.writeheader();w.writerows(metrics)
    for r in metrics:
        assert np.isfinite(list(r.values())).all()
        if r['horizon']==1:assert min(r['physical_r2'],r['progress_r2'])>0
if __name__=='__main__':main()
