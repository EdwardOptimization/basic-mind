import runtime
import numpy as np
import subprocess,json,csv,ctypes as ct,time,hashlib
from pathlib import Path
from gates import ptr,tests
from gpu_engine import train_go
from pgpe import utc
arms=['A','B','C','D']+[f'{a}{m}' for a in 'CD' for m in (4,8,32,64)]+['B-NoPlastic','D-NoPlastic','D-WrongTarget','D-DoubleScale']
caps=[8,8,16,16]+[4,8,32,64]*2+[8,16,16,16]
hands=[16,20,24]
def check(*names):
    for name in names:subprocess.run(['sha256sum','--quiet','-c',name+'.sha256'],check=True)
def seal(name,paths):
    with open(name+'.sha256','x') as f:subprocess.run(['sha256sum',*paths],check=True,stdout=f)
def dump(path,d):
    Path(path).write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def compilelib(src,tag):
    subprocess.run(['bash','build.sh',src,tag],check=True)
    return ct.CDLL(str(runtime.ROOT/'tmp'/f'{tag}.so'))
def inputs(exam):
    targets=train_go()[::375][:16].astype('d')
    if exam:
        check('initial','native','champion','frozen','hand24')
        r=np.random.default_rng(75248101)
        X=r.normal(size=(16,6))
        X=X/np.linalg.norm(X,axis=1)[:,None]*[.025,.025,.009,.55,.55,.55]
        assert (X!=0).all() and len(np.unique(X,axis=0))==16
        targets=np.vstack([targets,X])
    orders=[];eps=[];masks=[]
    for s in (range(8101,8133) if exam else range(8217,8233)):
        r=np.random.default_rng(s)
        def perm(n):
            u=r.permutation(n)
            if u[0]==12:u[[0,1]]=u[[1,0]]
            return u
        if exam:
            a=perm(32)
            orders.append(np.r_[a,a,perm(32)])
            masks.append([sum(1<<int(j) for j in r.choice(n,3+int(n>16),replace=False)) for n in hands])
        else:orders.append(np.r_[perm(16),r.permutation(16)[:8]])
        eps.append(r.standard_normal(((64 if exam else 24)*375,24)))
    return dict(targets=targets,order=np.array(orders,'i'),eps=np.array(eps),masks=np.array(masks,'i'))
def run(lib,inputs,n,idx,genes,exam):
    lesion=exam and idx<4
    if exam:
        arm='ABCD'.index(arms[idx][0])
        mode=[1,1,2,3][idx-12] if idx>=12 else 0
        jobs=[[arm,caps[idx],mode,s,arm,inputs['masks'][s,hands.index(n)]] for s in range(32)]
    else:
        jobs=[[idx,caps[idx],0,s,idx*8+c,0] for c in range(8) for s in range(16)]
    jobs=np.array(jobs,'i')
    N=len(jobs)
    seg=24 if not exam else (128 if lesion else 96)
    data=dict(metrics=np.zeros((N,seg,11)),series=np.zeros((N,seg,375,2)),ns=np.zeros((N,seg,375),'i'),sha=np.zeros((N,seg//32 if exam else 1,32),'u1'))
    lib.evaluate(n,N,int(exam),int(lesion),*[ptr(a) for a in [jobs,genes,inputs['targets'],inputs['order'],inputs['eps'],*data.values()]])
    data['jobs']=jobs
    audit(data,n,idx,exam)
    return data
def p99(ns):
    return float(np.quantile(ns,.99)/1e6)
def audit(data,n,idx,exam):
    m,x,ns=[data[k] for k in ('metrics','series','ns')]
    assert np.isfinite(m).all() and np.isfinite(x).all() and (ns>0).all()
    assert ((m[:,:,:2]>=0)&(m[:,:,:2]<=1.00000001)).all()
    assert np.array_equal(m[:,:,5],x[:,:,-1,0]) and np.allclose(m[:,:,6],x[:,:,:,1].sum(2),rtol=1e-12,atol=1e-14)
    assert np.all((x[...,0]>=1)&(x[...,0]<=caps[idx]))
    assert (x[...,1]>=0).all()
    assert not m[:,:96,7].any()
    if exam:
        assert not x[:,64:96,:,1].any()
        assert (x[:,64:96,:,0]==x[:,63,-1,0][:,None,None]).all()
        if idx<4:
            assert (m[:,96:120,7]==(3+int(n>16))*1500).all() and not m[:,120:,7].any()
        if idx in [12,13]:assert not x[:,8:,:,1].any()
    for l,r in slices(exam,idx):
        assert p99(ns[:,l:r])<20.
def slices(exam,idx):
    return ([(0,32),(32,64),(64,96)]+([(96,104),(104,120),(120,128)] if idx<4 else [])) if exam else [(0,24)]
def filename(exam,n,i):
    return 'raw/%s_%d_%s.npz'%('blind' if exam else 'val',n,arms[i])
def compare(path,data):
    with np.load(path) as old:
        assert set(old.files)==set(data)
        for k,v in data.items():
            if k!='ns':
                assert old[k].dtype==v.dtype and old[k].shape==v.shape and old[k].tobytes()==v.tobytes(),(path,k)
def collect(lib,exam,genes,replay=False):
    feed=inputs(exam)
    base='blind' if exam else 'val'
    if not replay:
        np.savez_compressed(f'raw/{base}_input.npz',**{k:v for k,v in feed.items() if k!='eps'})
    else:compare(f'raw/{base}_input.npz',{k:v for k,v in feed.items() if k!='eps'})
    results={}
    for i in range(16 if exam else 4):
        for n in hands[:3 if exam else 2]:
            t=time.monotonic()
            data=run(lib,feed,n,i,genes,exam)
            path=filename(exam,n,i)
            if replay:compare(path,data)
            else:np.savez_compressed(path,**data)
            results[i,n]=data['metrics']
            print(utc(),base,arms[i],n,'seconds',round(time.monotonic()-t,2),'p99 ms',p99(data['ns']),flush=True)
    return results
def select(results):
    vals=np.stack([[results[i,n] for n in [16,20]] for i in range(4)])
    scores=vals[...,:2].mean(axis=3).prod(axis=-1).reshape(4,2,8,16).mean((1,3))
    return scores,scores.argmax(1)
def champion_gate(g,tag):
    result,raw,_=tests(g,compilelib('tests',tag))
    assert result['spread']<1e-10 and not result['v_full_state_cpu']
    assert all(v['perm']<1e-15 and max(max(x) for x in v['scale_relL2_self_target_E'].values())<.01 for v in result['groups'])
    result.pop('v_full_state_gpu')
    return result,raw
def champions():
    return np.stack([np.load(f'raw/arm{a}.npz')['dna'] for a in 'ABCD'])
def main():
    check('initial','native')
    hist=np.load('raw/evolution.npz')
    assert hist['hist'].shape==(75,2,4,2,1024,3)
    pool=hist['candidates'].reshape(4,8,72)
    lib=compilelib('native','production')
    start=time.monotonic()
    scores,idx=select(collect(lib,False,pool))
    g=pool[np.arange(4),idx]
    dump('results/selection.json',dict(scores=scores.tolist(),winners=idx.tolist(),seconds=time.monotonic()-start))
    result,raw=champion_gate(g,'champ')
    dump('results/champion_gate.json',result)
    np.savez_compressed('raw/champ_gate.npz',**raw)
    for a,row in zip('ABCD',g):np.savez_compressed(f'raw/arm{a}.npz',dna=row)
    seal('champion',[f'raw/arm{a}.npz' for a in 'ABCD']+['results/champion_gate.json','raw/champ_gate.npz'])
    with open('LOCK.md','x') as f:
        print('# S2-H0b 四冠冻结\n',utc(),file=f)
        for a,j,s,d in zip('ABCD',idx,scores,g):
            print(f'\n{a} · 候选 {j}（从 0 计） · 健康分 {s[j]:.10f} · DNA SHA256 {hashlib.sha256(d.tobytes()).hexdigest()}',file=f)
    seal('frozen',['LOCK.md','initial.sha256','native.sha256','champion.sha256','raw/evolution.npz','results/selection.json','results/evolution.csv','results/timing.json',*sorted(Path('raw').glob('val*.npz'))])
    check('initial','native','frozen','champion')
    start=time.monotonic()
    collect(lib,True,champions())
    dump('results/blind_time.json',dict(seconds=time.monotonic()-start,finish=utc()))
    seal('blind',sorted(Path('raw').glob('blind*.npz')))
if __name__=='__main__':main()
