from neutral import *
from concurrent.futures import ThreadPoolExecutor
def jitter(seed):
    rng=np.random.default_rng(seed)
    u=rng.uniform(-.32,.32,(9000,20))
    return u
def test(n,seed):
    m=model(n); d=mj.MjData(m);stim=jitter(seed)[:,:n];w=np.empty((9000,3));R=np.empty(9)
    for t in range(9000):
        mj.mju_quat2Mat(R,d.qpos[3:7]); w[t]=R.reshape(3,3)@d.qvel[3:6]
        if not(d.qpos[0]**2+d.qpos[1]**2<.085**2 and .015<d.qpos[2]<.135):w[t]=0
        d.ctrl[:]=stim[t]
        mj.mj_step(m,d,nstep=4)
    assert not d.warning.number.any()
    return w
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(16) as ex:
        r={}
        for n in [16,20]:
            w=np.stack(list(ex.map(test,[n]*32,range(1100,1132))))
            k=np.stack([score(v,train_go(2200+i)) for i,v in enumerate(w)])
            np.savez_compressed(f'raw/shake{n}.npz',omega=w,k=k)
            r[str(n)]=dict(mean=k.mean(0).tolist(),max_abs=abs(k).max(0).tolist(),sd=k.std(0).tolist(),over=(abs(k)>=.02).sum(0).tolist())
        print(r)
        Path('results/jitter.json').write_text(json.dumps(r,indent=2))
