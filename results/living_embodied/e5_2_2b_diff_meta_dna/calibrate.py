from run import *
import os
scale=np.array([.68,.23,.28,.46,.48,.32,.33,.42,.42,.6,.5,.55])
mix=[10,2,40,32,10,8,40,32]
fields='healthy awake storm pre pure caps low repair_ms torque silent checks pure_active'.split()
def config(g):
    return [(1001+(g+8*k)%32,mask) for k,mask in enumerate([10,160,0,mix[g%8]])]
def simulate(dna,g):
    cfg=config(g)
    out=np.empty((len(dna),4,12))
    genes=dna.astype('d')
    for n,idx in [(8,[0,1,2]),(6,[3])]:
        seq=[weather(cfg[k][0],1,n,16500) for k in idx]
        masks=np.array([cfg[k][1] for k in idx],'i')
        y=np.empty((len(dna),len(idx),12))
        args=(masks,genes,*(np.concatenate(a) for a in zip(*seq)),y)
        f=getattr(lib(n),'train'+str(n));f.argtypes=[ct.c_int]*2+[ct.c_void_p]*6
        assert f(len(dna),len(idx),*(a.ctypes.data for a in args))==28
        out[:,idx]=y
    assert np.isfinite(out).all() and np.max(abs(out[:,:,8:10]))==0
    return out
def propose(g,rep):
    v=np.random.default_rng([1004+rep,g]).normal(size=(32,12))
    return np.concatenate([v,-v])
def rank(x):
    loss=(x[:,:,1:3].sum(2)>0).sum(1)+(x[:,:,7]>200).sum(1)
    score=np.where(x[:,:,6]>0,x[:,:,4]+2*x[:,:,5]+.25*x[:,:,3],0).mean(1)
    return np.lexsort((-score,loss)),loss,score
def move(c,v,s,u,order):
    w=np.log(8.5/np.arange(1,9));w/=w.sum()
    e=u[order[:8]];h=w@e
    v=.76*v+.056*h/max(1.e-10,np.linalg.norm(h))
    v*=.15/max(.15,np.linalg.norm(v))
    s=s*np.exp(.05*np.clip(w@(e*e-1),-1,1)-.008)
    return np.clip(c+v,-1.25,1.25),v,np.clip(s,.06,.4)
def calibrate(rep=0):
    checks('inputs','initial','world','meta','deploy','qualified')
    tag='calibration'+(str(rep) if rep else '')
    arms=names[1:3] if rep==0 else ['2B-repeat'+str(rep)]
    bases=np.stack([np.load(s)['dna'] for s in [src[0],'raw/Random-2B.npz'][:len(arms)]])
    states=[(np.zeros(12),np.zeros(12),np.full(12,.26)) for _ in arms]
    with open('results/'+tag+'.csv','w') as f:
        wr=csv.writer(f).writerow
        wr(['arm','gen','candidate','seed','test','mask',*fields,'loss','fitness','rank',*[f'c{i}' for i in range(12)]])
        for g in range(32):
            eps=propose(g,rep)
            dna=np.repeat(bases[:,None,:],64,axis=1)
            for i,(c,v,s) in enumerate(states):
                dna[i,:,-12:]=scale*np.clip(c+s*eps,-2,2)
            checkpoint=Path(f'raw/{tag}_{g:02}.npz')
            if checkpoint.exists():
                record=np.load(checkpoint)
                assert np.array_equal(dna,record['dna'])
                metrics=record['metrics']
            else:
                metrics=simulate(dna.reshape(-1,662),g).reshape(len(arms),64,4,12)
                np.savez_compressed('tmp/step.npz',dna=dna,metrics=metrics)
                os.replace('tmp/step.npz',checkpoint)
            for i,(arm,x) in enumerate(zip(arms,metrics)):
                order,loss,score=rank(x)
                for place,j in enumerate(order,1):
                    for k,(seed,mask) in enumerate(config(g)):
                        wr([arm,g,j,seed,tests[k],mask,*x[j,k],loss[j],score[j],place,*dna[i,j,-12:]])
                states[i]=move(*states[i],eps,order)
                print(time.ctime(),arm,g+1,loss[order[0]],round(score[order[0]],2),flush=True)
            f.flush()
    files=['results/'+tag+'.csv']
    for i,arm in enumerate(arms):
        dna=bases[i].copy()
        dna[-12:]=scale*states[i][0]
        path=f'raw/{arm}.npz'
        np.savez(path,dna=dna)
        files.append(path)
    freeze('frozen'+(str(rep) if rep else ''),files)
if __name__=='__main__':calibrate()
