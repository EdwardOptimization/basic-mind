from prior import *
from fastenv import FastEnv,sim
from blind_wrapper import *
import blind_wrapper
blind_wrapper.SoupEnv=FastEnv
from claimer import pure,excite
from cortex_l2 import SymCortex,signs
import sys,time
params=[.005,.6,0,.01,0]
config=[1,.8,.35,4,.01]
cfg=json.load(open('frozen.json'))
sizes=['C2','C3','C4','C5','C6','C7','C8','C9','C10','Y5','Tree7','Spider9']
def num(label):return int(''.join(filter(str.isdigit,label)))
def save(key,**data):
    check_mode()
    out={k:v.cpu().numpy() if t.is_tensor(v) else np.asarray(v) for k,v in data.items()}
    assert all(np.isfinite(x).all() for x in out.values())
    np.savez('raw/temp.npz',**out,audit=[calls['grad'],calls['backward'],t.cuda.max_memory_reserved()],lock=sha('frozen.json'))
    Path('raw/temp.npz').replace('raw/'+key+'.npz')
def exists(key):return Path('raw/'+key+'.npz').exists()
@t.no_grad()
def openloop(label):
    n=num(label)
    key=dict(zip(['C2','C3','C4','C6','C8','C10','Y5','Tree7','Spider9'],[*range(91000,91008),91016])).get(label,92000+n)
    p=list(range(-1,n-1)) if label.startswith('C') else None
    env=FastEnv(key,n,64,200,p=p)
    S=t.stack([env.s]+[env.step(u) for u in env.U.transpose(0,1)])
    U=t.stack(env.actions)
    if n!=9 or p:
        orig={}
        exec((B1/'soup_env.py').read_text(),orig)
        s,a,*_=orig['sim'](key,n,64,200,p=p)
        assert t.equal(s,S) and t.equal(a,U),label
    save(label,s=S,a=U,A=env.A)
    for seed in seeds:
        for k in range(4):
            net=read(seed,k)
            for rev in range(1+int(n in (6,8,10))):
                A=env.A.mT if rev else env.A
                z=t.zeros_like(S[0])
                P=[];R=[];O=[]
                for i,u in enumerate(U):
                    x,r=net(S[i],u,z,A)
                    P.append(x);R.append(r.sigmoid())
                    if i%10==0:
                        for v in U[i+1:i+10]:x,_=net(x,v,z,A)
                        O.append(x)
                save(f'{label}_{seed}_{k}_{rev}',p=t.stack(P),r=t.stack(R),o=t.stack(O))
    print(label,flush=True)

class Stack:
    def __init__(self,nets,m):self.nets,self.m=nets,m
    def __call__(self,x,a,z,A):
        axis=int(A.ndim==4)
        out=[net(*args) for net,args in zip(self.nets,zip(x.chunk(4,axis),a.chunk(4,axis),z.chunk(4,axis),A.chunk(4,0)))]
        return tuple(t.cat(v,axis) for v in zip(*out))

def stepper(fn):
    # warmup first call, replay with static inputs from second call onwards
    graph=None
    def step(*args):
        nonlocal graph,inputs,outputs
        if graph is None:
            graph=False
            return fn(*args)
        if graph is False:
            inputs=[x.contiguous().clone() for x in args]
            graph=t.cuda.CUDAGraph()
            with t.cuda.graph(graph,stream=t.cuda.current_stream()):
                outputs=fn(*inputs)
        for x,a in zip(inputs,args):x.copy_(a)
        graph.replay()
        return tuple(v.clone() for v in outputs)
    inputs=outputs=None
    return step

@t.no_grad()
def closed(seed,label,crawl):
    n=num(label)
    key=('walk' if crawl else 'track')+f'_{seed}_{label}'
    if exists(key):return
    start=time.time()
    m=8 if crawl else 4
    nets=[read(seed,k) for k in range(4)]
    saved=[p.clone() for net in nets for p in net.parameters()]
    extra={}
    if crawl:
        world=5000000+1000*seed+n
        body=BlindBodyWrapper(world,n,m,False,'',600)
        env=body.env
        u=excite(n,B,.36,125)
        trace=body.start(u)
        p,s,_,e=pure(u,trace[..., [1,4,5,7]])
        pair,sign,g=[t.stack(v) for v in zip(*([(body.p,body.sign,body.graph),(p,s,e)]*4))]
        sg=signs(world,B)
        brain=SymCortex(g,sg,[cfg['g0']]*m)
        state=body.sense()
        extra=dict(trace=trace,codes=u,pair=pair,sign=sign,g=g)
    else:
        env=FastEnv(820000+1000*seed+n,n,B,240,copies=5)
        phase=t.rand(B,n,device=D)*6.283185
        speed=t.rand(B,n,device=D)*.055+.045
        targets=1.65*(phase+speed*t.arange(247,device=D)[:,None,None]).sin()
        state=env.s.view(5,B,n,8).clone()
        g=env.A.expand(m,B,n,n).contiguous()
        extra=dict(target=targets[1:241])
    bank=Causal(Stack(nets,m),state[:m],[params]*m)
    hp=local_hp(state,[config]*m,g)
    prev=t.zeros_like(state[:m,...,0])
    ledger=[]
    def plan(x,goal,last,noise):return local(x,g,bank.predict,goal,last,noise,.3,.006,hp,ledger)
    act=stepper(plan)
    def learn(x,a,y):return (bank.update(x,shell(x,a),g,y,1,False),)
    update=stepper(learn)
    rows=[];peaks=[];actions=[]
    for i in range(600 if crawl else 240):
        goal=brain.target(i) if crawl else targets[i+1:i+7,None]
        prev,cost=act(state[:m],goal,prev,t.randn(2,K,B,n,device=D))
        if crawl:
            pos=env.x.clone()
            z=body.send((prev*sign).gather(2,pair.argsort(2)))
            dx=(env.x-pos).view(m,B)
        else:
            pd=(2*(goal[0]-state[-1,...,0])-.35*state[-1,...,1]).clamp(-1,1)
            z=env.step(t.cat([prev,pd]).flatten(0,1)).view(5,B,n,8)
        cost+=update(state[:m],prev,z[:m])[0] if i else bank.update(state[:m],shell(state[:m],prev),g,z[:m],0,False)
        red=(reflex(z)>=.5).float()
        if crawl:
            brain.observe(i,dx,red,t.rand(B,128,4,device=D),sg,False)
            cost+=brain.peak+sum(x.abs().amax() for x in brain.state())
            rows.append(dx*50000)
        else:rows.append(z[...,0])
        peaks.append(cost+z.abs().amax()+sum(x.abs().amax() for x in bank.state()))
        actions.append(red)
        state=z
    assert all(t.equal(a,b) and not b.requires_grad for a,b in zip(saved,[p for net in nets for p in net.parameters()]))
    assert ledger==[(32,6)]*4 and env.index==(750 if crawl else 240)
    save(key,data=t.stack(rows),red=t.stack(actions),peak=t.stack(peaks),energy=t.stack(env.E),commands=t.stack(env.actions),**extra)
    print(key,round(time.time()-start,2),t.cuda.max_memory_reserved(),flush=True)

if __name__=='__main__':
    assert sha('deploy.py')==Path('deploy.sha').read_text().strip()
    assert all(sha(p)==h for p,h in cfg['sha'].items())
    with t.cuda.stream(t.cuda.Stream()):
        check_mode()
        for seed in seeds:
            while not Path(f'raw/fit{seed}_3.json').exists():time.sleep(5)
            for label in ['C3','C4','C6','C8','C10','Y5','Tree7','Spider9']:
                closed(seed,label,True)
                if num(label)>=5:closed(seed,label,False)
        for label in sizes:
            if not exists(label+'_35_3_'+str(int(num(label) in (6,8,10)))):openloop(label)
