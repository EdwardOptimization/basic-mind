"""Independent recomputation of physical returns, rank, CPU optimizer and selection."""
import csv
from pathlib import Path
from sim import np,decode,schedule,margins,prefixes,run
from policy import GEN,POP,VALID,TRAIN,mixed

equal=np.testing.assert_array_equal

def close(a,b):
    np.testing.assert_allclose(a,b,atol=2e-6,rtol=1e-7)

def score(a):
    alive=1.-a[:,:,10]
    v=alive*a[:,:,6]
    return ((np.mean(v,1)+np.percentile(v,50,axis=1))/2+
            np.mean(alive*(2*a[:,:,7]+.25*a[:,:,13]+6),1))

def loss(a,p,gpu=False):
    assert np.isfinite(a).all() and not a[:,:,[5,11,18,20]].any()
    assert a[:,:,19].max() < (.5 if gpu else 1e-6)
    act=(a[:,:,1:4]).sum((1,2))
    excess=np.clip((a[:,:,4]-200)*(1-a[:,:,10]),0,None).sum(1)
    margin=p[:,:,:2].clip(min=0)
    return (margin.max((1,2))+.05*margin.sum((1,2))+
            .03*np.log1p(p[:,:,2:].sum((1,2)))+.05*np.log1p(act)+
            .1*np.log1p(excess/20)+5*a[:,:,21].sum(axis=1))

def rank(rec,penalty,fitness):
    close(penalty,rec['loss'])
    close(fitness,rec['fit'])
    # Use the original floating point order only for sub-ulp ties.
    order=np.array(sorted(range(len(fitness)),key=lambda i:(penalty[i],-rec['fit'][i])))
    equal(order,rec['order'])
    return order

def check_lineage(deep=False):
    root=Path("raw/generations")
    archive=[];origins=[];pick=None
    with open("results/evolution.csv") as f:
        stats=list(csv.DictReader(f))
    assert len(stats)==GEN==256 and len(list(root.glob("*.npz")))==GEN
    bank=np.load('raw/prefix.npy')
    if deep: equal(bank,prefixes())
    rng=np.random.default_rng(683503)
    c=np.zeros(52,'f')
    v=c.copy()
    sd=np.full_like(c,.36)
    centers=[]
    empty=[]
    unsafe=[]
    safe_fallen=0
    for gen,row in enumerate(stats,1):
        assert gen==int(row['gen']) and int(row['lives'])==gen*768
        r=dict(np.load(root/f'{gen:03}.npz'))
        seeds,cfg=schedule(gen)
        equal(r['seeds'],seeds)
        equal(r['cfg'],cfg)
        assert set(seeds)<=set(TRAIN) and len(set(seeds))==4
        assert list(cfg[:2,0])==[10,10] and cfg[2,0] in (2,8,32,128) and cfg[3,0] in (130,40)
        noise=rng.standard_normal((96,52),dtype='f')
        eps=np.concatenate((noise,-noise))
        equal(eps,r['epsilon'])
        dna=decode(c+sd*eps)
        equal(dna,r['dna'])
        a,p=r['metrics'],r['prefix']
        assert a.shape==(192,4,22) and p.shape==(192,32,4)
        if deep:
            equal(p,margins(dna,bank))
            equal(r['center_prefix'],margins(decode(r['center']),bank)[0])
        bad=loss(a,p,True)
        fit=.65*score(a)+.35*score(a[:,:2])
        order=rank(r,bad,fit)
        assert (bad==0).sum()==int(row['feasible'])
        close([float(row[k]) for k in ('min_loss','best_fit','center_margin')],
              [bad.min(),fit[order[0]],r['center_prefix'][:,:2].max()])
        if bad.min()==0: pick=gen,dna[order[0]]
        else: empty.append(gen)
        if gen%2==0 and pick:
            origins.append(pick[0]);archive.append(pick[1]);pick=None
        safe_fallen+=int(((bad==0)&(a[:,:,10].sum(1)>0)).sum())
        if r['center_prefix'][:,:2].max()>0: unsafe.append(gen)
        w=np.log(12.5/np.arange(1,13,dtype=float))
        w/=w.sum()
        z=eps[order[:12]].astype(float)
        step=w@z
        v=.82*v+.073*step/max(np.linalg.norm(step),1e-8)
        v*=min(1.,.16/np.linalg.norm(v))
        close(v,r['velocity'])
        close(np.clip(c+v,-3,3),r['center'])
        close(np.clip(sd*np.exp(.065*np.clip(w@(z*z-1),-1,1)-.002),.06,.6),r['sd'])
        assert np.any(r['center']!=c) and np.linalg.norm(r['velocity'])>0
        c,v,sd=r['center'],r['velocity'],r['sd']
        if gen%4==0:
            origins.append(-gen);archive.append(decode(c))
        if gen%16==0: centers.append(decode(c))
    t=dict(np.load("raw/tournament.npz"))
    equal(origins,t["origins"])
    equal(np.stack(archive),t["dna"])
    a,b,p=t['front'],t['mix'],t['prefix']
    assert a.shape==b.shape==(len(archive),16,22)
    assert set(mixed()[:,0])=={2,8,10,32,40,128,130}
    for z in (a,b):
        equal(z[:,:,1]+z[:,:,3]>0,p[:,16:,2:].sum(2)>0)
    if deep: equal(p,margins(t['dna'],bank))
    pen=loss(np.concatenate([a,b],1),p)
    order=rank(t,pen,.7*score(a)+.3*score(b))
    j=int(t["chosen"])
    assert order[0]==j and pen[j]==0
    d=t["dna"][j]
    equal(d,np.load("raw/evo_dna_warp_aligned.npz")["dna"])
    val=dict(np.load("raw/validation.npz"))
    equal(val["seeds"],VALID)
    equal(val["ids"],np.arange(16,GEN+1,16))
    z=np.random.default_rng(771633).normal(0,.36,(48,52))
    equal(z,val["z"])
    equal(val['dna'],np.vstack((decode(z),centers,d)))
    va=val['metrics']
    assert va.shape==(65,8,22) and np.isfinite(va).all() and not va[:,:,[11,18,20]].any()
    if deep:
        equal(a[j],run(d,TRAIN)[0])
        equal(b[j],run(d,TRAIN,cfg=mixed())[0])
        equal(va,run(val['dna'],VALID))
    def describe(a):
        healthy=a[:,10]==0
        v=a[:,6]*healthy
        return dict(falls=int((~healthy).sum()),healthy_awake=int((a[:,1]>0).sum()),
                    storm_awake=int((a[:,3]>0).sum()),return_ms=float(a[healthy,4].max(initial=0)),
                    pure_mean=v.mean(),pure_median=np.median(v),late_mean=(a[:,8]*healthy).mean())
    front=a[:,:,6]*(1-a[:,:,10])
    eligible=pen==0
    return dict(generations=GEN,training_lives=GEN*768,updates=GEN,all_infeasible=empty,
                unsafe_center_generations=unsafe,feasible_with_falls=safe_fallen,
                tournament_size=len(a),tournament_eligible=int(eligible.sum()),winner=j,
                eligible_front_peak_mean=front[eligible].mean(1).max(),
                eligible_front_peak_median=np.median(front[eligible],axis=1).max(),
                train_front=describe(a[j]),train_mix=describe(b[j]),validation=describe(va[-1]))
