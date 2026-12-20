# Healthy-only antithetic evolution strategy on TD3 policy, with common random numbers.
from train_base import *
import multiprocessing as mp
from pathlib import Path
def init():
    global policy,env
    policy=Birth().actor.eval()
    env=Quad(1)
@t.no_grad()
def fitness(job):
    w,seed=job
    t.nn.utils.vector_to_parameters(t.from_numpy(w),policy.parameters())
    env.r=np.random.default_rng(seed)
    x=env.reset(True)
    total=0
    for j in range(300):
        z=env.id if seed%2 else np.zeros(3)
        u=policy(t.from_numpy(np.concatenate((x,z)).astype('f'))).numpy()
        x,v,c=env.step(u)
        total+=v+.4*c+.35*x[24]
        if x[24]<.5:break
    return total
if __name__=='__main__':
    rng=np.random.default_rng(2)
    b=Birth().eval()
    b.load_state_dict(t.load('dev3/raw/innate_base.pt',map_location='cpu'))
    w=t.nn.utils.parameters_to_vector(b.actor.parameters()).detach().numpy()
    best=0
    with mp.get_context('fork').Pool(8,initializer=init) as pool:
        for g in range(120):
            eps=rng.standard_normal((16,len(w)),dtype=np.float32)
            seeds=rng.integers(10000,9999999,size=16)
            scores=np.array(pool.map(fitness,[(w+sign*.003*e,int(s)) for sign in (1,-1) for e,s in zip(eps,seeds)],chunksize=1)).reshape(2,16)
            coeff=(scores[0]-scores[1])/(scores.std()+1e-6)
            w+=.0015*(coeff@eps)/16
            if g%10==9:
                t.nn.utils.vector_to_parameters(t.from_numpy(w),b.actor.parameters())
                res=gate(b,336000)
                res['generation']=g+1
                Path(f'refine/results/g{g+1}.json').write_text(json.dumps(res,indent=2))
                a,p,h,i=[np.mean(y,0) for y in res['rows'].values()]
                print(g+1,*a,*h[:3],i[0],res['passed'],flush=True)
                merit=a[0]+200*(a[2]-1)+1000*res['passed']
                if merit>best:
                    best=merit
                    t.save(b.state_dict(),'refine/raw/innate_base.pt')
                    t.save({k:v for k,v in b.state_dict().items() if k.startswith(('actor','gru','id'))},'refine/raw/static_rma.pt')
                    json.dump(res,open('refine/results/base_gate.json','w'),indent=2)
                if res['passed']:break
