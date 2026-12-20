from gate import Quad,Net,History,t,np
from living_mind import Mind,flatten
from time import perf_counter_ns
import json,hashlib,sys
from pathlib import Path
ARMS=['L1b-LivingMind','L1b-SplitAdam','Online-Adam','Static-RMA','Passive']
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def digest(m):return hashlib.sha256(flatten(m.parameters()).detach().numpy().tobytes()).hexdigest()
def probe(model,seed):
    q=Quad(seed)
    x=q.reset()
    out=[]
    rng=np.random.default_rng(32000+seed)
    angles=rng.uniform(-np.pi,np.pi,1501)
    targets=np.cumsum(rng.uniform(.6,1,(1501,1))*np.stack((np.cos(angles),np.sin(angles)),1),0)
    j=0
    q.goal=targets[j];x=q.obs()
    for _ in range(1500):
        with t.no_grad():a=model(t.tensor(x)).tanh().numpy()
        x,v,c=q.step(a)
        if c:
            j+=1
            q.goal=targets[j];x=q.obs()
        out.append([v*1000,c,x[24]>=.8])
    return np.array(out)
def run(arm,seed,cfg,counter=False,steps=13500):
    t.manual_seed(9000+seed)
    q=Quad(seed)
    o=q.reset()
    rng=np.random.default_rng(seed+8000)
    noise=rng.normal(size=(steps+1,38))
    noise[1500:3000]*=10
    force=np.zeros((steps,3))
    force[1500:3000:75,:2]=rng.normal(0,18,force[1500:3000:75,:2].shape)
    nuisance=np.random.default_rng(900+seed).normal(size=(steps,8)) if counter else np.zeros((steps,8))
    def sense(o,i,unused):return t.tensor(o+.002*noise[i],dtype=t.float32)
    x=sense(o,0,nuisance[0])
    mind=None
    if arm in ARMS[:3]:
        mind=Mind(38,8,t.load('raw/warm.pt',weights_only=True),arm,**cfg)
        base=mind.actor
    elif arm==ARMS[3]:
        pack=t.load('raw/static_rma.pt',weights_only=True)
        net=Net(1);hist=History()
        net.load_state_dict(pack['policy']);hist.load_state_dict(pack['history'])
        net.requires_grad_(False);hist.requires_grad_(False)
        h=None
        base=net.actor
    trace=[]
    extra={}
    for i in range(steps):
        if mind and i in (3000,12000):
            extra[str(i)]=probe(base,seed)
            extra['hash'+str(i)]=digest(base)
        prev=q.prev.copy()
        start=perf_counter_ns()
        if mind:
            a=mind.act(x)
            win=mind.winner
        elif arm==ARMS[3]:
            z,h=hist(t.cat([x,t.as_tensor(prev,dtype=t.float32)])[None,None],h)
            a=net.actor(t.cat([x,z.flatten()])).tanh()
        else:a=t.zeros(8)
        u=a.numpy()
        elapsed=(perf_counter_ns()-start)/1e6
        if mind and mind.awake:
            u=(a+.12*t.randn_like(a)).clamp(-1,1).numpy()
        goal=q.goal.copy()
        o,v,c=q.step(u,3000<=i<12000,force[i],True)
        y=sense(o,i+1,nuisance[i])
        if mind:
            rec,upd=mind.observe(x,t.tensor(u),y,3*v+10*c+.3-2*(1-o[24])-.06*np.mean((u-prev)**2)-12*(o[24]<.45))
            flags=[win,mind.surprise,rec,upd,mind.awake,any(p.grad is not None for p in base.parameters())]
        else:flags=[0]*6
        trace.append([1000*v,c,o[24]>=.8,q.pen*1000,elapsed,*flags,*q.d.qpos[:2],*goal,*u,*force[i]])
        x=y
    return dict(trace=np.array(trace),**extra)
if __name__=='__main__':
    lock=json.load(open('frozen.json'))
    assert lock['gate'] and all(sha(p)==h for p,h in lock['hashes'].items())
    for seed in range(101,111):
        for arm in ARMS:
            p=Path(f'raw/{arm}_{seed}.npz')
            assert not p.exists()
            data=run(arm,seed,lock['configs'].get(arm,{}))
            np.savez_compressed(p,**data)
            print(p,flush=True)
