import runtime
import ctypes as ct, subprocess, json, csv, sys
from pathlib import Path
import numpy as np
import gpu_engine as ge
from warp_brain import Brain
import pipeline as p
from train import PGPE
T=256
def ptr(x):
    return ct.c_void_p(x.ctypes.data)

def fixture(n):
    rng=np.random.default_rng(91500+n)
    x=rng.standard_normal((T,68)).astype('f')
    x[:,:50]*=.2
    x[:,62:65]=np.load("raw/demos_train.npz")["s_other"][n%12,:T]
    x[:,65]=0
    x[:,66:]=1
    return x.astype('d')

def gates(champ):
    ge.init()
    subprocess.run(['bash','build.sh','tests','gates'],check=True)
    lib=ct.CDLL(str(runtime.ROOT/'tmp/gates.so'))
    genes=np.stack(p.loadgenes()) if champ else np.stack([PGPE().mean[i,i%2] for i in range(4)]).astype('f')
    names=p.arms[:len(genes)]
    cases=[(a,m) for a in range(4) for m in ([8] if a<2 else [8,16,32])]
    N=len(cases)
    lib.silent.restype=ct.c_double
    results={}
    for a,g in enumerate(genes):
        lib.checkmath(a,ptr(g))
        lib.tiecheck(a,ptr(g))
        results[names[a]]=dict(reference_max=0 if a==0 else None,odd_trials=100000,odd=0,zero=0,y0=0,v_injection=0,gpu_v_injection=0,
            permutations=48,imu_permutations=48,perm_error=0.,imu_error=0.,scaling=[],parity={},readonly_ticks=64)
        if a&1:
            costs=[lib.silent(a,ptr(g),m) for m in ([8] if a==1 else [8,16,32])]
            assert min(costs)>0 and np.ptp(costs)<1.e-12
            results[names[a]].update(silent_drift=0,uniform_remodel_total=costs)
    for n in [6,8,12]:
        x=fixture(n)
        labels=np.array([7,8,6],'i')
        bus=np.array([1,2,4,5,6,7,8,9])
        gold=[]
        for a,cap in cases:
            g=genes[a]
            v=results[names[a]]
            if a==0:lib.reference(a,n,T,ptr(g),ptr(x))
            def trace(data,sp,lab=labels):
                out=np.zeros((T,52))
                lib.tracebrain(a,n,T,ptr(g),ptr(data),ptr(out),ptr(lab),cap)
                assert np.isfinite(out).all()
                return out
            def feat(data):
                out=np.zeros((T,27))
                lib.features(a,n,T,ptr(g),ptr(data),ptr(out))
                return out
            if cap==8:
                base=feat(x)
                for factor in [.1,10.]:
                    data=x.copy()
                    data[:,n:2*n]*=factor
                    data[:,3*n+bus]*=factor
                    data[:,62:65]*=factor
                    scaled=feat(data)
                    for group,l,h in [('imu',0,8),('dq',8,8+n),('self',20,23),('target',23,26),('E',26,27)]:
                        def error(sl):
                            u=base[sl,l:h]
                            z=np.linalg.norm(scaled[sl,l:h]-u)
                            return float(z/np.linalg.norm(u)) if u.any() else (0. if z==0 else None)
                        v['scaling'].append(dict(n=n,group=group,factor=factor,tick0=error(0),full=error(slice(None)),after_first=error(slice(1,None))))
                    data=x.copy()
                    data[:,62:65]*=factor
                    scaled=feat(data)
                    for group,l,h in [('teacher_f',23,26),('teacher_E',26,27)]:
                        v['scaling'].append(dict(n=n,group=group,factor=factor,tick0=error(0),full=error(slice(None)),after_first=error(slice(1,None))))
            rng=np.random.default_rng(314+n)
            for sp in [0]:
                ref=trace(x,sp)
                gold.append(ref)
                ro=x.copy()
                ro[-64:,66:]=0
                trace(ro,sp)
                for i in range(48):
                    q=rng.permutation(n)
                    data=x.copy()
                    data[:,:3*n]=x[:,:3*n].reshape(T,3,n)[:,:,q].reshape(T,-1)
                    data[:,50:50+n]=x[:,50+q]
                    err=np.max(abs(trace(data,sp)[:,:n]-ref[:,q]))
                    v['perm_error']=max(v['perm_error'],err)
                    order=rng.permutation(bus)
                    data=x.copy()
                    data[:,3*n+bus]=x[:,3*n+order]
                    remap=np.array([bus[np.where(order==k)[0][0]] for k in labels],'i')
                    v['imu_error']=max(v['imu_error'],np.max(abs(trace(data,sp,remap)[:,:n]-ref[:,:n])))
        idx,caps=np.repeat(np.array(cases),3,axis=0).T

        gpu=Brain(3*N,n,'B')
        gpu.birth(genes[idx],idx,caps)
        out=np.empty((T,N,n+7))
        for t,d in enumerate(x):
            obs=np.ones(3*N)
            cmd=np.repeat(d[62:67,None],3*N,1).astype('f')
            cmd[3]+=np.tile([0,1000,-1000],N)
            gpu.cmd.assign(cmd)
            gpu.x.assign(np.repeat(d[:3*n+14,None],3*N,1).astype('f'))
            gpu.eps.assign(np.repeat(d[50:50+n,None],3*N,1).astype('f'))
            gpu.flags.assign(np.array([np.ones(3*N),np.ones(3*N),obs],'i'))
            gpu.tick()
            for key in ['out','cost','work','ch','cen','osc','h','syn','agc','f','energy','b']:
                u=getattr(gpu,key).numpy().reshape(-1,N,3)
                assert np.isfinite(u).all() and (u==u[:,:,:1]).all(),key
            h=gpu.h.numpy()[:,::3].copy()
            assert not h[9].any()
            ac=h[7].astype(int)
            assert np.array_equal(ac,[v[t,13] for v in gold])
            for ii,(_,cap) in enumerate(cases):
                k=ac[ii]
                assert 1<=k<=cap
                assert not gpu.osc.numpy()[k:cap,:,3*ii].any()
                assert not gpu.syn.numpy()[:,:,2*k:2*cap,3*ii].any()
                assert not gpu.f.numpy()[2*k:2*cap,3*ii].any()
            cost=gpu.cost.numpy()[:,::3]
            out[t]=np.vstack([gpu.out.numpy()[:,::3],cost[0],cost[4],h[11],cost[2],cost[3],h[12],cost[5]]).T
        for i,r in enumerate(gold):
            a,cap=cases[i]
            v=results[names[a]]
            pred=out[:,i]
            err=abs(pred-np.column_stack([r[:,:n],r[:,[15,24,25,26,27,28,32]]]))
            m=dict(action=err[:,:n].max(),**dict(zip(['ATP_total','ATP_active','col','remodel','dither','td_diagnostic','remodel_total'],err[:,n:].max(0))))
            m.update(active_diff=0,min_gpu=pred[:,n].min(),min_cpu=r[:,15].min())
            v['parity'][f'n{n}_M{cap}']=m
            
        print('tested width',n,flush=True)
    failures=[]
    for arm,v in results.items():
        for key in ['perm_error','imu_error']:
            if not v[key]<1e-12:failures.append([arm,key,v[key]])
        for z in v['scaling']:
            if not z['after_first']<.02:failures.append([arm,'scaling',z])
        for case,row in v['parity'].items():
            for k,u in row.items():
                if k=='td_diagnostic':continue
                if not (u>=.70 if k.startswith('min') else u<(1e-4 if champ else 1e-5)):failures.append([arm,case,k,u])
    return dict(utc=p.utc(),champions=champ,ticks=T,arms=results,failures=failures,passed=not failures)

if __name__=='__main__':
    name=sys.argv[1]
    assert name in ['pre','champion']
    p.check('initial','sources','training')
    if name=='champion':p.check('frozen')
    target=f'raw/{name}.json'
    assert not Path(target).exists()
    g=gates(name=='champion')
    p.dump(target,g)
    with open('results/unit_scaling.csv','a' if name=='champion' else 'x') as f:
        w=csv.writer(f)
        if name=='pre':w.writerow(['stage','arm','n','group','factor','tick0','full','after_first'])
        for a,v in g['arms'].items():
            for z in v['scaling']:w.writerow([name,a,*z.values()])
    print('failures',g['failures'],flush=True)
    assert g['passed']
    if name=='pre':p.seal('pre',['initial.sha256','sources.sha256','training.sha256',target])
    if name=='champion':p.seal('champion',['frozen.sha256',target,'results/unit_scaling.csv','training.sha256'])
