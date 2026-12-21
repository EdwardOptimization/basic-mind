from world import *
import rule as R
import torch.nn.functional as F
import math
B=128
def base(n):
    d=3*n+14
    path='../e3_scale500k_multimorph/raw/'+('net' if n==8 else 'crawler')+'.bin'
    a=t.from_numpy(np.fromfile(path,'f')).cuda()
    layers=[]
    for i,j in [(d,128),(128,128),(128,n),(d+n,64),(64,64),(64,d)]:
        w,b,a=a.split([i*j,j,len(a)-(i+1)*j])
        layers.append((w.view(j,i),b))
    assert len(a)==2*d
    return layers,*a.chunk(2)
class Task:
    def __init__(self,n,data,theta,g,c):
        self.n=n; self.d=n*3+14;self.theta=theta;self.g=g;self.c=c
        spec,a,s=data
        mask=spec[:,3]==0
        self.spec=spec[mask]; self.a=a[mask,::32,:self.d].contiguous();self.snap=s[mask]
        self.worlds=[member(n,k) for k in (0,1)]
        self.layers,self.scale,self.err=base(n)
        self.wa=R.walsh(device);self.sc=R.scales(device)
        self.ou_noise=t.empty(32,B,n,18,device=device)
        self.obs_noise=t.empty(44,B,self.d,device=device)
        self.fixed,self.state=self.start()
        self.graph=None
    def start(self):
        n=self.n;d=self.d
        idx=t.randint(len(self.spec),(B,),device=device)
        j=t.randint(25,(B,),device=device)
        spec=self.spec[idx]
        snap=self.snap[idx,j]
        x=self.a[idx,j]
        mean,vec,var,num,ex,err,mag,resp,stats=snap.split([128,384,3,1,d,d,d,n,3],1)
        vec=vec.view(B,3,128)
        valid=(spec[:,1]==0)|(spec[:,1]==1)|(spec[:,1]==6)|(spec[:,1]==7)
        storm=(spec[:,1]==1)|(spec[:,1]==7)
        perturb=(t.rand(B,1,device=device)<.72)&(~valid[:,None])
        gain=1+perturb*(t.rand(B,n,device=device)*1.1-.65)
        sign=1-2*(perturb&(t.rand(B,n,device=device)<.14)).float()
        mix=perturb[:,:,None]*t.randn(B,n,n,device=device)*.045
        dom=params(spec,n)
        amp=.0005*(1+9*storm.float()[:,None])*(1+perturb*t.rand(B,1,device=device)*4)
        weight=t.rand(B,1,device=device)
        fixed=[valid.float(),dom,amp,weight,gain*sign,mix]
        zeros=t.zeros((B,n,18),device=device)
        state=[x,ex,err,mag,resp,mean,vec,var,num,stats[:,0],stats[:,1],stats[:,2],zeros,zeros.clone(),
               t.zeros((B,n,18,4),device=device),t.zeros(B,device=device)]
        return [a.contiguous() for a in fixed],[a.contiguous() for a in state]
    def window(self):
        p=R.split(self.theta)
        g,c,n=self.g,self.c,self.n
        valid,dom,amp,weight,gains,mix=self.fixed
        a,b,actor,pa,pb,pc=self.layers
        state=self.state
        silent=[]; penalty=[];reads=[];online=[];upr=[];gates=[]
        for i in range(44):
            pure=i>=32
            x,ex,err,mag,resp,mean,vec,var,num,mu,fast,vol,ou,e,cell,count=state
            obs=x+amp*self.obs_noise[i]
            h=F.linear(F.linear(obs,*a).tanh(),*b).tanh()
            y=F.linear(h,*actor)
            if not pure:num=num+1
            alpha=0 if pure else 1/num
            mean=mean+alpha*(h-mean)
            r=h-mean
            z=[];vs=[];vv=[]
            for j in range(3):
                q=vec[:,j]
                unit=q*t.rsqrt(1e-12+q.square().sum(1,True))
                yj=(unit*r).sum(1,True)
                vj=var[:,j:j+1]+alpha*(yj.square()-var[:,j:j+1])
                z.append((yj*t.rsqrt(vj+.001)).clamp(-3,3))
                vs.append(q+alpha*(yj*r-q));vv.append(vj)
                r=r-unit*yj
            vec=t.stack(vs,1);var=t.cat(vv,1);z=t.cat(z,1)
            err=err+g[0]*((ex-obs).abs()-err)
            mag=mag+g[0]*(obs.abs()-mag)
            l,k=(err/(g[1]+mag+g[2]*self.scale*self.err)).topk(2).values.unbind(-1)
            resp=resp+.04*(obs[:,n:2*n].abs()-resp)
            count=t.where(l>=3.65,count+1,0.)
            ctrl=R.head(p,g,c,l,k,mu,fast,vol,cell,count)
            u,f,ou=R.action(g,c,self.wa,obs,y,z,cell,ou,None if pure else self.ou_noise[i],ctrl,pure)
            ex=obs+F.linear(F.linear(F.linear(t.cat([obs,u],1),*pa).tanh(),*pb).tanh(),*pc)*self.scale
            # Hidden perturbation on the delayed actuator response; preserve observed command.
            prev=x[:,2*n:3*n]
            actual=(prev*gains+t.bmm(mix,prev[:,:,None]).squeeze(2)).clamp(-1,1)
            applied=t.cat([x[:,:2*n],actual,x[:,3*n:]],1)
            (x1,v1),(x2,v2)=[m(applied,u,dom) for m in self.worlds]
            nx=weight*x1+(1-weight)*x2
            v=(weight*v1+(1-weight)*v2).squeeze(1).clamp(-1.25,1.25)
            # Finite proxy support, without straight-through gradients.
            m=self.worlds[0];lo=m.mx[:self.d]-6*m.sx[:self.d];hi=m.mx[:self.d]+6*m.sx[:self.d]
            x=nx.clamp(lo,hi)
            if not pure:
                cell,e,(mu,fast,vol)=R.learn(p,g,c,obs,R.soft(8*resp),l,v,(mu,fast,vol),cell,ou,e,f,ctrl,self.sc)
                online.append(v)
                penalty.append((u-y.tanh()).square().mean(1))
            else:
                reads.append(v)
                upr.append(F.relu(.9-x[:,3*n]).square())
            gates.append(ctrl[0])
            silent.append(ctrl[5].square()*valid)
            state=[x,ex,err,mag,resp,mean,vec,var,num,mu,fast,vol,ou,e,cell,count]
            if i==31:carry=state
        def avg(rows):return t.stack(rows).mean(0)
        def hurt(rows):return (avg(rows)*(1-valid)).sum()/(1-valid).sum().clamp_min(1)
        speed=hurt(reads); live=hurt(online);sil=avg(silent).mean()
        loss=-speed-.08*live+.3*hurt(upr)+.01*hurt(penalty)+.003*cell.square().mean()+.5*sil
        grad=t.autograd.grad(loss,self.theta)[0]
        return [u.detach() for u in carry],grad,t.stack([loss,speed,live,sil,hurt(gates),cell[...,0].square().mean().sqrt()]).detach()
    def capture(self):
        self.ou_noise.normal_();self.obs_noise.normal_()
        for i in range(2):self.window()
        self.graph=t.cuda.CUDAGraph()
        with t.cuda.graph(self.graph,stream=t.cuda.current_stream()):
            self.carry,self.grad,self.metrics=self.window()
        print('captured',self.n,t.cuda.memory_allocated()/1e9,flush=True)
    def episode(self):
        fixed,state=self.start()
        for u,v in zip(self.fixed+self.state,fixed+state):u.copy_(v)
        grads=[];ms=[]
        for _ in range(3):
            self.ou_noise.normal_();self.obs_noise.normal_()
            self.graph.replay()
            grads.append(self.grad.clone());ms.append(self.metrics.clone())
            for u,v in zip(self.state,self.carry):u.copy_(v)
        self.theta.grad=t.stack(grads).mean(0)
        return t.stack(ms)
def train():
    import hashlib
    t.manual_seed(1002)
    dna=R.initial()
    random=Path('raw/Random-2B.npz')
    if random.exists():assert np.array_equal(np.load(random)['dna'],dna)
    else:np.savez(random,dna=dna)
    print(time.ctime(),t.cuda.get_device_name(),t.__version__,hashlib.sha256(random.read_bytes()).hexdigest())
    data=load_samples()
    g,core,c=t.tensor(dna,device=device).split([21,629,12])
    theta=nn.Parameter(core.clone())
    opt=t.optim.AdamW([theta],lr=.003,weight_decay=.01,fused=True)
    sched=t.optim.lr_scheduler.CosineAnnealingLR(opt,1200,eta_min=.0002)
    tasks={n:Task(n,data[n],theta,g,c) for n in (8,6)}
    for task in tasks.values():task.capture()
    with open('results/bptt.csv','w') as f:
        wr=csv.writer(f).writerow
        wr('step n lr grad_norm cell_grad head_grad loss pure32 pure64 pure96 online silent active wrms'.split())
        for i in range(1200):
            n=(8,6)[i%2]
            met=tasks[n].episode()
            gn=t.nn.utils.clip_grad_norm_([theta],.5,error_if_nonfinite=True)
            vals=t.cat([t.stack([gn,theta.grad[:528].norm(),theta.grad[528:].norm(),met[:,0].mean()]),met[:,1],met[:,2:].mean(0)]).tolist()
            assert np.isfinite(vals).all()
            wr([i+1,n,opt.param_groups[0]['lr'],*vals])
            opt.step();sched.step()
            if i<2 or (i+1)%50==0:
                f.flush();print(time.ctime(),i+1,vals,flush=True)
    learned=t.cat([g,theta.detach(),c]).cpu().numpy()
    assert np.isfinite(learned).all() and np.linalg.norm(learned-dna)>0
    np.savez('raw/MetaEvoDNA-2B.npz',dna=learned)
    print('finished',time.ctime(),t.cuda.max_memory_allocated()/1e9)
if __name__=='__main__':
    with t.cuda.stream(t.cuda.Stream()):train()
