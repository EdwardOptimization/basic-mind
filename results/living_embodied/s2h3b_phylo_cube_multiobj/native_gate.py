from neutral import *
from hands import objects
from concurrent.futures import ProcessPoolExecutor
import itertools
def test(args):
    obj,n,i=args
    m=model(n,obj);d=mj.MjData(m);mj.mj_forward(m,d)
    assert d.ncon==0 and not d.qfrc_constraint[6:].any() and m.opt.iterations==24
    stim=np.zeros((T,n)) if i==-1 else (stimulus(n)[:,i-32] if i>=32 else np.random.default_rng(90000+i).uniform(-.32,.32,(T,20))[:,:n])
    log=np.zeros((T*4,12));R=np.empty(9);f=np.flatnonzero(m.geom_contype==4)[0]
    count=n//4;it=0
    for t in range(T*4):
        if not t%4:d.ctrl[:]=stim[t//4]
        mj.mj_step(m,d)
        mj.mju_quat2Mat(R,d.qpos[3:7])
        log[t,:3]=d.qvel[:3];log[t,3:6]=R.reshape(3,3)@d.qvel[3:6];log[t,6:9]=d.qpos[:3]
        log[t,9:11]=d.ncon,d.nefc
        it=max(it,int(d.solver_niter[0]))
        if i==-1 and t>=2000:
            count=min(count,len({int((j-f)//4) for c in d.contact if c.dist<=0 for j in c.geom if j>=f}))
    assert not d.warning.number.any() and np.isfinite(log).all()
    if i>=32 or i==-1:np.savez_compressed(f'raw/native{obj}{n}_{i}.npz',log=log,stim=stim)
    w=np.vstack([np.zeros(3),log[3:-1:4,3:6]])
    k=score(w,train_go(91000+i))
    return dict(**stats(log[None])[0],K=k.tolist(),iterations=it,contacts=count if i==-1 else None)
if __name__=='__main__':
    with ProcessPoolExecutor(16) as pool:
        results={}
        for obj,n in itertools.product(objects,(16,20)):
            r=list(pool.map(test,[(obj,n,i) for i in [-1,32,33,*range(32)]]))
            results[obj+str(n)]=r
            print(obj,n,r[0]['contacts'],min(t['U'] for t in r),max(t['iterations'] for t in r),max(t['peak_constraints'] for t in r),[t['std'] for t in r[1:3]],np.max(abs(np.mean([t['K'] for t in r[3:]],0))),flush=True)
            Path('results/native_gate.json').write_text(json.dumps(results,indent=1))
    Path('results/injury.json').write_text(json.dumps([injury(n) for n in [16,20]]))
