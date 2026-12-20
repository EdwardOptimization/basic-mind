from train_base import Birth,reward,Quad,np,t,time,json,hashlib
from living_mind import Mind,SHA
from pathlib import Path
import sys
ARMS=['L1-LivingMind','L1-SplitAdam','Online-Adam','Static-RMA','Passive']
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def locked():
    f=json.loads(Path('frozen.json').read_text())
    assert f['dna']==SHA and f['formal']==list(range(101,111))
    assert json.loads(Path('results/base_gate.json').read_text())['passed']
    for p,h in f['hashes'].items():assert digest(p)==h,p
    return f
def noise(r,k):
    amp=10 if 1500<=k<3000 else 1
    return r.normal(size=38).astype('f')*.001*amp,r.normal(size=3)*amp*.8*(r.random()<.04)
def simulate(seed,arm,lr,folder):
    t.manual_seed(seed)
    rng=np.random.default_rng(seed+42)
    b=Birth().eval()
    b.load_state_dict(t.load('raw/innate_base.pt',weights_only=True))
    if arm==3:b.load_state_dict(t.load('raw/static_rma.pt',weights_only=True),strict=False)
    mind=Mind(b,38,8,3,arm==0,lr,arm==2,slice(0,16))
    e=Quad(seed);x=e.reset();h=None
    def probe():
        env=Quad(seed+9000);a=env.reset();out=[];state=None
        with t.no_grad():
            for _ in range(1500):
                X=t.from_numpy(a)
                if arm==3:
                    z,state=b.gru(X[None],state)
                    u=b.actor(t.cat([X,b.id(z[0]).tanh()])).numpy()
                elif arm==4:u=np.zeros(8)
                else:u=(mind.learner if arm==2 else mind.base).actor(t.cat([X,mind.z])).numpy()
                a,v,c=env.step(u)
                out.append([v*1000,c,a[24]])
        return out
    rows=[];probes=[];actions=[];poses=[];goals=[];forces=[];contacts=[]
    n,f=noise(rng,0)
    X=t.from_numpy(x+n)
    for k in range(13500):
        if k in (3000,12000):probes.append(probe())
        with t.no_grad():
            begin=time.perf_counter_ns()
            if arm==4:u=np.zeros(8,dtype='f')
            elif arm==3:
                z,h=b.gru(X[None],h)
                u=b.actor(t.cat([X,b.id(z[0]).tanh()])).numpy()
            else:u=mind.reflex(X).numpy()
            ms=(time.perf_counter_ns()-begin)*1e-6
        active=mind.active;silent=mind.learner is None
        goals.append(e.goal.copy());forces.append(f);actions.append(u)
        y,v,c=e.step(u,3000<=k<12000,f,True)
        poses.append(e.d.qpos.copy())
        contacts.append([int(any(0 in pair and i in pair for pair in e.d.contact.geom)) for i in (3,5,7,9)])
        n,f=noise(rng,k+1)
        Y=t.from_numpy(y+n)
        upd=False
        if arm<3:upd=mind.observe(X,u,float(reward(X.numpy(),u,v,c)),Y)
        X=Y
        rows.append([v*1000,c,y[24],e.pen*1000,ms,active,upd,mind.score,silent and mind.learner is not None,mind.active])
    assert all(p.grad is None and t.equal(p,q) for p,q in zip(mind.base.parameters(),b.parameters()))
    np.savez_compressed(Path(folder)/f'{seed}_{ARMS[arm]}.npz',rows=rows,actions=actions,poses=poses,goals=goals,forces=forces,contacts=contacts,probes=probes)
if __name__=='__main__':
    s,a=map(int,sys.argv[1:3])
    if s in (1,2):simulate(s,a,float(sys.argv[3]),sys.argv[4])
    else:
        cfg=locked()
        assert s in cfg['formal'] and a in range(5)
        simulate(s,a,cfg['rates'][a],'raw')
