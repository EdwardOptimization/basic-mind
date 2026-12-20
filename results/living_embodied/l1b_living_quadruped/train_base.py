import numpy as np, multiprocessing as mp, csv
from quad_env import Quad
import torch as t
from torch import nn
from torch.distributions import Normal
N=80
T=64
def worker(k,pipe):
    env=[Quad(90000+8*k+i) for i in range(8)]
    age=np.zeros(8,int)
    obs=[q.reset(True) for q in env]
    while True:
        pipe.send((np.array(obs),np.array([q.id for q in env])))
        u=pipe.recv()
        if u is None:return
        out=[]
        for i,q in enumerate(env):
            diff=u[i]-q.prev
            o,v,c=q.step(u[i])
            assert min(q.m.actuator_gear[:,0])>0 and q.m.dof_damping[7]==.36
            age[i]+=1
            fall=o[24]<.45
            done=fall or age[i]>=500
            reward=3*v+10*c+.3-2*(1-o[24])-.06*np.mean(diff**2)-12*fall
            out.append((reward,done,v,c,o[24]>=.8))
            if done:age[i]=0
            obs[i]=q.reset(True) if done else o
        pipe.send(np.array(out))
def mlp(i,o,h=128):
    return nn.Sequential(nn.Linear(i,h),nn.Tanh(),nn.Linear(h,h),nn.Tanh(),nn.Linear(h,o))
class Net(nn.Module):
    def __init__(self,rma):
        super().__init__()
        self.enc=nn.Sequential(nn.Linear(3,32),nn.Tanh(),nn.Linear(32,6),nn.Tanh()) if rma else None
        self.actor=mlp(38+6*rma,8)
        self.value=mlp(38+6*rma,1)
        self.actor[-1].weight.data.mul_(.1)
    def forward(self,x):
        o=x[...,:38]
        if self.enc is not None:o=t.cat([o,self.enc(x[...,38:])],-1)
        return self.actor(o),self.value(o).squeeze(-1)
def train(rma,pipes,log):
    t.manual_seed(7654+rma)
    net=Net(rma).cuda()
    opt=t.optim.Adam(net.parameters(),lr=.0005)
    def get():
        o,e=zip(*(p.recv() for p in pipes))
        return t.as_tensor(np.concatenate([np.vstack(o),np.vstack(e)],1),dtype=t.float32,device='cuda')
    x=get()
    for it in range(580):
        batch=[]
        sd=.46-.30*it/580
        with t.no_grad():
            for j in range(T):
                mu,val=net(x)
                a=mu+sd*t.randn_like(mu)
                u=a.tanh().cpu().numpy()
                for i,p in enumerate(pipes):p.send(u[i*8:i*8+8])
                info=t.as_tensor(np.vstack([p.recv() for p in pipes]),dtype=t.float32,device='cuda')
                batch.append((x,a,mu,val,info))
                x=get()
            X,A,M,V,I=map(t.stack,zip(*batch))
            adv=t.empty_like(V)
            nxt=net(x)[1]
            gae=0
            for j in reversed(range(T)):
                disc=.99*(1-I[j,:,1])
                gae=I[j,:,0]+disc*(nxt+.95*gae)-V[j]
                adv[j]=gae
                nxt=V[j]
            ret=(adv+V).flatten()
            adv=((adv-adv.mean())/(adv.std()+1e-6)).flatten()
            X,A,M=[z.flatten(0,1) for z in (X,A,M)]
        opt.param_groups[0]['lr']=.0005*(1-.85*it/580)
        for _ in range(6):
            for b in t.randperm(N*T,device='cuda').split(512):
                m,v=net(X[b])
                ratio=(((A[b]-M[b]).square()-(A[b]-m).square()).sum(1)/ (2*sd**2)).exp()
                loss=-t.minimum(ratio*adv[b],ratio.clamp(.8,1.2)*adv[b]).mean()+.25*(v-ret[b]).square().mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),1.)
                opt.step()
        row=[rma,it+1,(it+1)*N*T,*I.mean((0,1)).tolist(),t.cuda.max_memory_reserved()]
        csv.writer(log).writerow(row)
        log.flush()
        if (it+1)%20==0:
            print(row,flush=True)
            t.save(net.cpu().state_dict(),f'raw/ppo{rma}_{it+1}.pt')
            net.cuda()
    return x
if __name__=='__main__':
    t.set_num_threads(1)
    t.cuda.set_per_process_memory_fraction(2.45*1024**3/t.cuda.get_device_properties(0).total_memory)
    with open('results/train_curve.csv','w') as log:
        log.write('teacher,iteration,steps,reward,done,velocity,capture,upright,reserved_bytes\n')
        for rma in (0,1):
            pipes=[]
            for k in range(10):
                a,b=mp.Pipe()
                mp.get_context('fork').Process(target=worker,args=(k,b),daemon=True).start()
                pipes.append(a)
            train(rma,pipes,log)
            for p in pipes:p.send(None)
