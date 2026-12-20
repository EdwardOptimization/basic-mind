from quad_env import Quad,np
import torch as t, torch.nn as nn,copy,time,json,hashlib
t.set_num_threads(1)
def net(n,m,actor=False):
    return nn.Sequential(nn.Linear(n,128),nn.ELU(),nn.Linear(128,128),nn.ELU(),nn.Linear(128,m),nn.Tanh() if actor else nn.Identity())
class Birth(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor=net(41,8,True)
        self.q=nn.ModuleList([net(49,1),net(49,1)])
        self.pred=net(38,38)
        self.gru=nn.GRU(38,32,batch_first=True)
        self.id=nn.Linear(32,3)
def reward(x,u,v,c):
    return 2*v+c+.6*x[...,24]-.09*(u**2).mean(-1)-.04*(x[...,28:31]**2).sum(-1)
@t.no_grad()
def evaluate(b,seed,rma=False,inj=False,passive=False):
    e=Quad(seed);x=e.reset();h=None;out=[]
    for i in range(1500):
        X=t.from_numpy(x)[None]
        z=t.zeros(1,3)
        if rma:
            y,h=b.gru(X,h);z=b.id(y).tanh()
        u=np.zeros(8) if passive else b.actor(t.cat([X,z],1))[0].numpy()
        x,v,c=e.step(u,inj,audit=True)
        out.append((v*1000,c,x[24]>.5,e.pen*1000))
    a=np.array(out)
    return [float(a[:,0].mean()),int(a[:,1].sum()),float(a[:,2].mean()),float(a[:,3].max())]
def gate(b,step):
    rows={k:[evaluate(b,s,**kw) for s in (1,2)] for k,kw in [('base',{}),('passive',dict(passive=True)),('healthy',dict(rma=True)),('injured',dict(rma=True,inj=True))]}
    a,p,h,i=[np.mean(y,0) for y in rows.values()]
    ok=a[0]>=100 and a[2]>=.95 and a[1]>=2 and h[0]>0 and i[0]<.5*h[0] and abs(p[0])<5 and p[1]==0
    return dict(step=step,columns=['mm_s','captures','upright','peak_mm'],rows=rows,passed=bool(ok))
def train():
    t.cuda.set_per_process_memory_fraction(2.45*2**30/t.cuda.get_device_properties(0).total_memory)
    t.manual_seed(1);rng=np.random.default_rng(2)
    b=Birth().cuda();target=copy.deepcopy(b).requires_grad_(False)
    opts=[t.optim.Adam(m.parameters(),lr=.0003,fused=True) for m in [b.actor,b.q,b.pred,nn.ModuleList([b.gru,b.id])]]
    N=8;L=24000
    env=[Quad(1+i%2+1000*i) for i in range(N)]
    buf=t.empty(L,N,92,device='cuda')
    start=time.time()
    curve=open('results/train_curve.csv','w')
    print('steps,seconds,mm_s,captures,upright,peak_mm,rma_mm_s,inj_mm_s,reserved',file=curve)
    best=-1e9
    for j in range(45000):
        if j%300==0:
            x=np.stack([e.reset(True) for e in env]);z=np.stack([e.id for e in env]).astype('f')
        with t.no_grad():
            u=b.actor(t.tensor(np.c_[x,z],device='cuda')).cpu().numpy()
            u=np.clip(u+rng.normal(size=u.shape)*(.5 if j<500 else .23),-1,1).astype('f')
        y,v,c=zip(*(e.step(a) for e,a in zip(env,u)))
        y=np.stack(y);r=reward(x,u,np.array(v),np.array(c))
        done=y[:,24]<.45
        buf[j%L]=t.as_tensor(np.c_[x,z,u,r,done,y,z],dtype=t.float32,device='cuda')
        x=y
        for k in np.flatnonzero(done):
            x[k]=env[k].reset(True);z[k]=env[k].id
        if j<256:continue
        ix=t.randint(max(0,j-L+1),j-3,(512,1),device='cuda')
        seq=buf[(ix+t.arange(5,device='cuda'))%L,t.randint(N,(512,1),device='cuda')]
        X,A,R,D,Y=seq[:,0].split([41,8,1,1,41],1)
        mask=((ix+t.arange(5,device='cuda'))%300!=299)*(1-seq[:,:,50])
        weights=(.96*mask).cumprod(1)
        R=R+(weights[:,:-1]*seq[:,1:,49]).sum(1,keepdim=True)
        Z=seq[:,-1,51:]
        with t.no_grad():
            U=(target.actor(Z)+(.15*t.randn_like(A)).clamp(-.25,.25)).clamp(-1,1)
            T=R+weights[:,4:5]*t.minimum(*(q(t.cat([Z,U],1)) for q in target.q))
        def update(i,loss):
            opt=opts[i];opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        update(1,sum((q(t.cat([X,A],1))-T).square().mean() for q in b.q))
        if j%2==0:
            S=X.clone();S[:256,-3:]=0
            update(0,-b.q[0](t.cat([X,b.actor(S)],1)).mean())
            with t.no_grad():
                for m,n in [(target.actor,b.actor),(target.q,b.q)]:
                    t._foreach_lerp_(list(m.parameters()),list(n.parameters()),.01)
            update(2,(b.pred(X[:,:38])-(Y[:,:38]-X[:,:38])).square().mean())
        if j%8==0:
            ix=t.randint(min(j+1,L)-24,(64,1),device='cuda')+t.arange(24,device='cuda')
            seq=buf[ix,t.randint(N,(64,1),device='cuda')]
            update(3,(b.id(b.gru(seq[:,:,:38])[0]).tanh()-seq[:,:,38:41]).square().mean())
        if (j+1)%3000==0:
            model=copy.deepcopy(b).cpu().eval()
            res=gate(model,(j+1)*N)
            a,p,h,i=[np.mean(y,0) for y in res['rows'].values()]
            row=[res['step'],time.time()-start,*a,h[0],i[0],t.cuda.max_memory_reserved()]
            print(row,flush=True);print(*row,sep=',',file=curve,flush=True)
            score=a[0]+10000*res['passed']
            if score>best:
                best=score
                t.save(model.state_dict(),'raw/innate_base.pt')
                t.save({k:w for k,w in model.state_dict().items() if k.startswith(('actor','gru','id'))},'raw/static_rma.pt')
                json.dump(res,open('results/base_gate.json','w'),indent=2)
            if res['passed']:break
if __name__=='__main__':train()
