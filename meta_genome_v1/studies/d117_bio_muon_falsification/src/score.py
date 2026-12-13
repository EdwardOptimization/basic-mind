"""Prespecified primary statistics. Read compact outcomes; use only integer paired numerators."""
from run_d117 import *
import csv

OUTCOME=np.array([4,2,24,-48],np.int16)
CONTRAST=[('return',0),('return',1),('return',2),('lag',1),('net',1),('lag',2),('net',2)]
def trials(worlds,code,stats):
    length=code.shape[-1]
    assert length in (1024,2560)
    k=1 if length==1024 else 3
    assert np.all(code>>14==2) and np.all((code&7)<=5) and np.all((code>>3&7)<=5)
    outcome=OUTCOME[code>>6&3]
    marks=np.array([[384*(j+1)+turn(w,c) for j,c in enumerate(SHIFT[:2*k])] for w in worlds[:,0]])
    idx=marks[:,::2,None]+np.arange(128)
    def window(place):
        return np.take_along_axis(outcome[:,:,None,:],place[None,:,:,:],axis=-1)
    a=window(idx-128);b=window(idx);back=window(marks[:,1::2,None]+np.arange(128))
    def lag(y):
        return np.where((y==24).any(-1),(y==24).argmax(-1),128)
    def total(y):return y.sum(-1,dtype=np.int64)
    def hit(y):return total(y==24)
    def harm(y):return total(y<0)
    raw=dict(net=total(outcome),win=hit(outcome),hurt=harm(outcome),pre=total(a),change=total(b),lag=lag(b),
             miss=(hit(b)==0).astype(np.int64),change_win=hit(b),change_hurt=harm(b),pre_win=hit(a),
             return_wait=lag(back),return_win=hit(back),return_hurt=harm(back),
             first16=total(back[...,:16]),last16=total(back[...,-16:]),final=total(outcome[...,-128:]))
    raw['return']=total(back)
    eq(raw['net'],stats[...,0]);eq(raw['win'],stats[...,2]);eq(raw['hurt'],stats[...,1])
    eq(raw['lag'][...,0],stats[...,30]);eq(raw['change'][...,0],stats[...,25])
    eq(raw['change_win'][...,0],stats[...,29]);eq(raw['change_hurt'][...,0],stats[...,26])
    return raw
def denominator(metric,length):
    if metric in ('net','win','hurt'):return length
    if metric in ('lag','return_wait','miss'):return 1
    if metric in ('first16','last16'):return 16
    return 128
def signs():
    bits=np.arange(1<<N)[:,None]>>np.arange(N)
    return (1-2*(bits&1)).astype('i8')
def gate(panel,name,baseline,d,denom,lattice,rng):
    assert d.shape==(N,) and d.dtype==np.int64
    values=d/denom
    mean=float(d.sum())/(denom*N)
    count=int(np.count_nonzero(lattice@d>=d.sum()))
    p=count/(1<<N)
    adj=min(1.,p*14)
    resample=d[rng].sum(1)/(N*denom)
    lower,lo,hi=np.quantile(resample,[.05/14,.025,.975])
    superiority=name=='return' or baseline==2
    accepted=(mean>0 and lower>0 and adj<=.05) if superiority else (mean>=0 and lower>=0)
    return dict(panel=panel,metric=name,baseline=baseline,direction='control - 3' if name=='lag' else '3 - control',
                rule='superior' if superiority else 'noninferior0',positive=int(np.sum(d>0)),
                numerator=d.tolist(),denom=denom,mean=mean,lower=float(lower),adjusted=adj,
                ci=[float(lo),float(hi)],tail=count,exact=p,point_nonnegative=mean>=0,passed=bool(accepted))
def write_csv(root,file,rows):
    with (root/file).open('x') as stream:
        writer=csv.DictWriter(stream,list(rows[0]))
        writer.writeheader();writer.writerows(rows)
def judge(root,out):
    g,z=inputs(root)
    design=sha(root/'design.json')
    checks=[];seeds=[];panels={};bycycle=[];conditions=[]
    lattice=signs()
    draws=np.random.default_rng(1170913).integers(0,N,size=(100000,N))
    for panel in REPS:
        base=[];rec=[];worlds=[];length=DUR[panel]
        for i in range(N):
            job=f'{panel}_{i:02}'
            with np.load(root/'fields'/(job+'.npz'),allow_pickle=False) as f:
                p,w,t=unpack_job(g,z,job)
                assert str(f['design'])==design and 'A100' in str(f['device'])
                eq(f['genomes'],p);eq(f['worlds'],w)
                trace=f['trace'];r=f['records']
                assert trace.shape==(len(p),W,t) and r.shape==(len(p),W,80)
                assert np.all(r[...,64:71]==np.asarray(WORK)*2*t) and not r[...,[59,79]].any()
                eq(f['compared'],[len(p)*W*2*t*EVENT,len(p)*W*BINS])
                base.append(trials(w,trace,r));rec.append(r);worlds.append(w)
        data={k:np.stack([x[k] for x in base]) for k in base[0]}
        zhere=np.stack(worlds)
        npz(out,'windows_'+panel+'.npz',worlds=zhere,**data)
        results=np.stack(rec)
        metrics={}
        for key,m in data.items():
            scale=denominator(key,length)
            raw=m.reshape(N,m.shape[1],-1)
            metrics[key]=raw.mean(2)/scale
        for i in range(N):
            for arm in range(results.shape[1]):
                seeds.append(dict(panel=panel,seed=i,arm=arm,**{k:float(v[i,arm]) for k,v in metrics.items()}))
        for cycle in range(data['lag'].shape[-1]):
            for arm in range(results.shape[1]):
                bycycle.append(dict(panel=panel,cycle=cycle+1,arm=arm,
                   **{k:float(v[:,arm,:,cycle].mean()/denominator(k,length)) for k,v in data.items() if v.ndim==4}))
        for band,mask in [('clean',(zhere[...,4]==0)&(zhere[...,5]==0)),
                          ('noise_only',(zhere[...,4]!=0)&(zhere[...,5]==0)),
                          ('damage_only',(zhere[...,4]==0)&(zhere[...,5]!=0)),
                          ('both',(zhere[...,4]!=0)&(zhere[...,5]!=0))]:
            for arm in range(results.shape[1]):
                conditions.append(dict(panel=panel,band=band,arm=arm,worlds=int(mask.sum()),
                   **{k:float(v[:,arm][mask].mean()/denominator(k,length)) for k,v in data.items()}))
        panels[panel]=dict(means={k:v.mean(0).tolist() for k,v in metrics.items()},
                           counts={k:results[...,j].sum((0,2)).tolist() for j,k in enumerate(NAMES)
                                   if k not in ('hash_heap','hash_upstream','hash_imprint')})
        if panel=='anchor':
            assert round(float(metrics['pre'].mean()),3)==14.126
            assert round(float(metrics['return'].mean()),3)==5.582
        else:
            assert panels[panel]['counts']['redirected'][3]>0 and panels[panel]['counts']['eligible'][3]>0
            for key,baseline in CONTRAST:
                raw=data[key]
                total=raw.reshape(N,4,-1).sum(-1,dtype='i8')
                d=(total[:,3]-total[:,baseline])*(-1 if key=='lag' else 1)
                denom=raw[0,0].size*denominator(key,length)
                checks.append(gate(panel,key,baseline,d,denom,lattice,draws))
    assert len(checks)==14
    passed=sum(x['passed'] for x in checks)
    save(out,'statistics.json',dict(design=design,arms=ARM,panels=panels,checks=checks,passed=passed,
                                    all_behavior=passed==14,technical_clearance='see independent audit'))
    write_csv(out,'per_seed.csv',seeds);write_csv(out,'cycles.csv',bycycle)
    write_csv(out,'strata.csv',conditions)
    print('behavioral checks',passed,'of',len(checks),flush=True)
if __name__=='__main__':
    judge(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
