"""Prespecified primary statistics. Read compact outcomes; use only integer paired numerators."""
from run_d118 import *
import csv

OUTCOME=np.array([4,2,24,-48],np.int16)
CONTRAST={'single':[('restore',0),('restore',1),('first_B',1),('net',1)],
          'triple':[('restore',0),('restore',1),('first_B',1),('net',1)],
          'novel':[('first_B',1),('new_C',1),('net',1),('floor',0)]}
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
             second_wait=lag(back),second_win=hit(back),second_hurt=harm(back),
             first16=total(back[...,:16]),last16=total(back[...,-16:]),final=total(outcome[...,-128:]))
    raw['second']=total(back)
    eq(raw['net'],stats[...,0]);eq(raw['win'],stats[...,2]);eq(raw['hurt'],stats[...,1])
    eq(raw['lag'][...,0],stats[...,30]);eq(raw['change'][...,0],stats[...,25])
    eq(raw['change_win'][...,0],stats[...,29]);eq(raw['change_hurt'][...,0],stats[...,26])
    raw['first_B']=raw['lag'][...,0]
    raw['first_miss']=raw['miss'][...,0]
    raw['second_miss']=(hit(back)==0).astype(np.int64)
    return raw
def denominator(metric,length):
    if metric in ('net','win','hurt'):return length
    if metric in ('lag','second_wait','miss','first_miss','first_B','second_miss'):return 1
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
    adj=min(1.,p*12)
    resample=d[rng].sum(1)/(N*denom)
    lower,lo,hi=np.quantile(resample,[.05/12,.025,.975])
    accepted=bool(mean>0 and lower>0 and adj<=.05)
    label='1 - 3' if name in ('first_B','new_C') else '3 - 0.95*0' if name=='floor' else '3 - control'
    return dict(panel=panel,metric=name,baseline=baseline,direction=label,
                rule='retain95' if name=='floor' else 'superior',positive=int(np.sum(d>0)),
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
    draws=np.random.default_rng(1180913).integers(0,N,size=(100000,N))
    for panel in REPS:
        base=[];rec=[];worlds=[];length=DUR[panel]
        for i in range(N):
            job=f'{panel}_{i:02}'
            with np.load(root/'fields'/(job+'.npz'),allow_pickle=False) as f:
                p,w,t=unpack_job(g,z,job)
                assert str(f['design'])==design and 'A100' in str(f['device'])
                eq(f['genomes'],p);eq(f['worlds'],w)
                trace=f['trace'];r=f['records']
                assert trace.shape==(len(p),W,t) and r.shape==(len(p),W,96)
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
                                   if k not in ('hash_heap','hash_upstream','state_digest')})
        if panel=='novel':assert metrics['net'][:,0].mean()>0
        for name,baseline in CONTRAST[panel]:
            key={'restore':'second','new_C':'second_wait','floor':'net'}.get(name,name)
            raw=data[key]
            total=raw.reshape(N,4,-1).sum(-1,dtype='i8')
            denom=raw[0,0].size*denominator(key,length)
            if name=='floor':
                d=20*total[:,3]-19*total[:,0];denom*=20
            elif name in ('first_B','new_C'):d=total[:,1]-total[:,3]
            else:d=total[:,3]-total[:,baseline]
            checks.append(gate(panel,name,baseline,d,denom,lattice,draws))
    assert len(checks)==12
    passed=sum(x['passed'] for x in checks)
    save(out,'statistics.json',dict(design=design,arms=ARM,panels=panels,checks=checks,passed=passed,
                                    all_behavior=passed==12,technical_clearance='see independent audit'))
    write_csv(out,'per_seed.csv',seeds);write_csv(out,'cycles.csv',bycycle)
    write_csv(out,'strata.csv',conditions)
    print('behavioral checks',passed,'of',len(checks),flush=True)
if __name__=='__main__':
    judge(Path(sys.argv[1]).resolve(),Path(sys.argv[2]).resolve())
