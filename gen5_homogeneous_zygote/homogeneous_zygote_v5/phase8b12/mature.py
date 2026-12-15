"""Independent preflight evolution and confirmation. Never imports the formal champions."""
import ctypes as ct, time, numpy as np
from evolve import start,select,schedule,trial
SITES=(91,92)
SIZE=192
STEPS=112
WIDTH=16
RUNOFF=1011000000
FIRST=1020000000
def inputs(site,gen,p):
    perm,keys=schedule(site,gen,SIZE,WIDTH)
    a=keys.copy(); a[:,:,3]=0; keys[:,:,3]=1
    return p[:,perm],np.stack([a,keys]),np.argsort(perm,axis=1)
def train(lib,progress=False):
    p=[np.stack([start(i)[:SIZE]]*2) for i in SITES]
    hist=[];total=[]
    for g in range(STEPS):
        chunks=[inputs(i,g,v) for i,v in zip(SITES,p)]
        a,b,order=[np.ascontiguousarray(y) for y in zip(*chunks)]
        result=trial(lib,'evaluate',a.reshape(-1,80),b.reshape(-1,4)).reshape(len(SITES),2,WIDTH,SIZE,12)
        assert (result[...,0]==np.maximum(result[...,10]-41000,0)).all()
        t=np.take_along_axis(result,np.array(order)[:,None,:,:,None],axis=3).sum(2)
        hist.append(p);total.append(t)
        p=[np.stack([select(y,r,g,i) for y,r in zip(v,x[:,:,0])]) for i,v,x in zip(SITES,p,t)]
        if progress and (g%16==0 or g==STEPS-1):
            print(g,t[:,0,:,0].max(1)/WIDTH,t[:,0,:,6].mean(1)/WIDTH,flush=True)
    return dict(pop=np.array(hist),totals=np.array(total))
def finalists(v):
    j=np.argsort(-v['totals'][-1,:,:,:,0],axis=2,kind='stable')[:,:,:16]
    return np.take_along_axis(v['pop'][-1],j[:,:,:,None],axis=2).transpose(1,0,2,3).reshape(2,-1,80)
def runoff_inputs(v):
    y=finalists(v)
    n=y.shape[1]; q=np.random.default_rng(RUNOFF)
    order=np.argsort(q.random((256,n)),axis=1)
    a=np.empty((2,256,n//4,4),np.int32)
    a[:,:,:,0]=RUNOFF+np.arange(256)[:,None]
    a[:,:,:,1]=2+np.arange(256)[:,None]%2
    a[:,:,:,2]=q.integers(1<<31,size=(256,n//4),dtype=np.int32)
    a[:,:,:,3]=np.arange(2)[:,None,None]
    return y[:,order].copy().reshape(-1,80),a.reshape(-1,4),np.argsort(order,axis=1)
def runoff(lib,v):
    a,b,rank=runoff_inputs(v)
    y=trial(lib,'evaluate',a,b).reshape(2,256,-1,12)
    v['runoff']=np.take_along_axis(y,rank[None,:,:,None],axis=2)
def winners(v):
    f=finalists(v)
    ix=v['runoff'][:,:,:,0].sum(1).argmax(1)
    return f[0,ix[0]].view('i1'),f[1,ix[1]].view('i1'),f[0].view('i1')
if __name__=='__main__':
    import sys
    t=time.monotonic()
    lib=ct.CDLL(sys.argv[1])
    v=train(lib,True);runoff(lib,v)
    print(time.monotonic()-t,v['runoff'][:,:,:,0].mean(1).max(1))
    np.savez_compressed(sys.argv[2],**v)
def layout(v,which=None,base=FIRST,n=256):
    from protocol import JOBS,CAPS
    gene,solo,others=winners(v)
    panels={'solo':(2,1,[(i,1 if i in (3,4) else 32) for i in range(27)]),'pvp':(2,4,[(i,1 if i in (3,4) else 32) for i in range(27)]),
        'orbit':(1,1,[(i,32) for i in range(3)]),**{a:(b,1,[(0,c) for c in CAPS]) for b,a in enumerate(('sparse','low','medium','high'))}}
    jobs={}
    for pi,(panel,(m,size,arms)) in enumerate(panels.items()):
        if which is not None:
            if panel not in which: continue
            arms=[arms[i] for i in which[panel]]
        group=np.zeros((len(arms),n),JOBS)
        group['n']=size
        group['test']=np.array([a for a,_ in arms])[:,None]
        group['cap']=np.array([b for _,b in arms])[:,None]
        group['orbit']=int(panel=='orbit')
        for j in range(n):
            key=base+pi*1000+j
            seat=j%size
            random=np.random.default_rng(key)
            ex=random.choice(len(others),size=size-1,replace=False)
            init=random.integers(-64,64,80,dtype='i1')
            g=group[:,j];g['seed']=key;g['focus']=seat;g['mode']=m+(j%2 if panel in ('solo','pvp') else 0)
            g['genome'][:,seat]=gene
            g['genome'][g['test']==8,seat]=init
            g['genome'][g['test']==4,seat]=solo
            for k in range(size-1):g['genome'][:,(seat+1+k)%size]=others[ex[k]]
        jobs[panel]=group
    return jobs
def explore(lib,jobs):
    from protocol import experiment
    all_records=experiment(lib,np.concatenate([x.ravel() for x in jobs.values()]),24)
    ptr=0;data={}
    for k,v in jobs.items():
        data[k]=all_records[ptr:ptr+v.size].reshape(v.shape)
        ptr+=v.size
    return data

# Selection ends at the development runoff. The following original panel
# contrasts are checks on a fixed winner, never parent or champion scores.
FIELDS='R alive steps energy hard acid first_hard first_acid tracking cell_ticks peak three_colors graph_three first_cracks cracks first_sour sour hurt first_hurt'.split()
def reduce(records):
    return {p:np.array(x[FIELDS],dtype=[(k,'i8') for k in FIELDS]) for p,x in records.items()}

def criteria(v,tables,tests):
    import stats
    from protocol import ACTIONS,CAPS
    tests={r['name']:r for r in tests}
    assert len(tests)==71
    checks={}; detail={}
    for k in ('solo','pvp'):
        x=tables[k][0]
        w=x[x['R']>0];h=x[x['alive']==1]
        assert len(x)==256 and len(h)
        q={name:[int(h['first_'+name].sum()),int((h[name]-h['first_'+name]).sum())]
           for name in ('hard','acid','cracks','hurt','sour')}
        info=detail[k]=dict(n=len(x),survivors=len(h),mean_R=float(x['R'].mean()),profitable=len(w),
            coverage=int((w['three_colors']>0).sum()),path=int((w['graph_three']>0).sum()),survivor_totals=q)
        checks[k+'/R']=info['mean_R']>=9000
        checks[k+'/connected']=len(w)>0 and min(info['coverage'],info['path'])>=.99*len(w)
        for label,ids in (('senses',[1,2]),('spectrum',[7,10,11,12,18,21,22,26]),('tissue',[3,4,5,6,16,17])):
            checks[k+'/'+label]=all(tests[k+'/R/'+ACTIONS[i]]['pass'] for i in ids)
        for z in ('net_late_minus_early','toxic_avoidance'):
            name=k+'/'+z
            t=tests[name]
            info[z]=dict(mean=t['mean'],p=t['p'],holm=t['holm'])
            checks[name]=t['pass'] and t['p']<.0005
        checks[k+'/counts']=q['hard'][1]>=q['hard'][0] and 100*q['acid'][1]<=65*q['acid'][0]
    checks['tracking']=all(tests['tracking/'+z]['pass'] for z in ('positive','zero','live'))
    for k in ('medium','high'):
        u=tables[k]
        d=detail[k]=dict(R=u['R'].mean(1).tolist(),shells=u['hard'].mean(1).tolist(),
                         N768=(u['cell_ticks'].mean(1)/768).tolist())
        steps=[f'{a}_{b}' for a,b in zip(CAPS,CAPS[1:]) if all(tests[f'{k}/adjacent_{z}_{a}_to_{b}']['pass'] for z in ('R','hard'))]
        d['joint_steps']=steps
        checks[k+'/steps']=len(steps)>=2
        checks[k+'/slopes']=all(tests[k+'/capacity_'+z]['pass'] for z in ('R','shells'))
        checks[k+'/retention']=all(d[z][5]>=.90*d[z][4] for z in ('R','shells'))
    checks['development']=all(tests['development/high_minus_sparse'+e]['pass'] for e in ('','_768'))
    diff=tests['development/high_minus_sparse_768']['mean']
    checks['margin']=diff>=4.
    detail['high_minus_sparse_768']=diff
    checks['runoff']=float(v['runoff'][0,:,:,0].mean(0).max())>=9000
    return dict(sites=list(SITES),generations=STEPS,rows=SIZE,worlds=WIDTH,
            first=schedule(SITES[0],0,SIZE,WIDTH)[1][0,0,0].item(),paired_first=FIRST,runoff_first=RUNOFF,
            runoff_R=v['runoff'][:,:,:,0].mean(1).max(1).tolist(),champions=[a.tolist() for a in winners(v)[:2]],
            panels=detail,checks={k:bool(t) for k,t in checks.items()},**{'pass':all(checks.values())})

def inspect(v,td):
    from protocol import lib_at
    import stats
    lib=lib_at(td)
    records=explore(lib,layout(v))
    tables=reduce(records)
    tests=stats.family(tables)
    profile=criteria(v,tables,tests)
    print('development',profile['panels'],'failed',[k for k,t in profile['checks'].items() if not t],flush=True)
    return tables,tests,profile

def replay_pedigree(v):
    assert v['pop'].shape==(STEPS,len(SITES),2,SIZE,80)
    for j,site in enumerate(SITES):
        p=np.stack([start(site)[:SIZE]]*2)
        for t in range(STEPS):
            assert np.array_equal(p,v['pop'][t,j])
            p=np.stack([select(x,z,t,site) for x,z in zip(p,v['totals'][t,j,:,:,0])])
    assert v['runoff'].shape==(2,256,32,12)
    assert np.all(v['runoff'][...,0]==np.maximum(v['runoff'][...,10]-41000,0))
