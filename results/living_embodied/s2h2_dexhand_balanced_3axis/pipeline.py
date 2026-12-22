from pgpe import *
from streams import schedule,basis,breakdown
import ctypes as ct,itertools,hashlib
def ptr(a):
    assert a.flags.c_contiguous
    return ct.c_void_p(a.ctypes.data)
arms=list('ABCD')+[a+str(m) for a in 'ABCD' for m in ([0] if a in 'CD' else [])+[4,8,32]]+[a+'-'+mode for mode in ['NoPlastic','WrongTarget','DoubleScale','90g'] for a in 'ABCD']
caps=[int(a[1:]) if a[1:].isdigit() else 16 for a in arms]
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
    targets=basis.copy()
    if exam:
        check('initial','training','native','champion','frozen','sealed_blind')
        diag=np.array(list(itertools.product((-1.,1.),repeat=3)))/np.sqrt(3.)
        targets=np.vstack((targets,diag))
        assert len(np.unique(targets,axis=0))==14
    orders=[];eps=[];masks=[]
    for s in (range(8101,8133) if exam else range(8217,8233)):
        r=np.random.default_rng(s)
        if exam:
            orders.append(np.concatenate([r.permutation(14) for _ in range(3)]))
            masks.append([sum(1<<int(j) for j in r.choice(n,3+int(n>16),replace=False)) for n in hands])
        else:orders.append(schedule(s))
        eps.append(np.random.default_rng(s+100000).standard_normal((11200 if exam else 7500,24)))
    return dict(targets=targets,order=np.array(orders,'i'),eps=np.array(eps),masks=np.array(masks,'i'))
def run(lib,inputs,n,idx,genes,exam):
    lesion=exam and idx<4
    if exam:
        arm='ABCD'.index(arms[idx][0])
        mode=(idx-18)//4+1 if 18<=idx<30 else 0
        jobs=[[arm,caps[idx],mode,s,arm,inputs['masks'][s,hands.index(n)]] for s in range(32)]
    else:
        jobs=[[idx,16,0,s,idx*8+c,0] for c in range(8) for s in range(16)]
    jobs=np.array(jobs,'i')
    N=len(jobs)
    seg,T=((84,18200) if lesion else (42,11900)) if exam else (30,7500)
    data=dict(metrics=np.zeros((N,seg,9)),series=np.zeros((N,T,6)),ns=np.zeros((N,T),'i'),sha=np.zeros((N,seg,32),'u1'))
    lib.evaluate(n,N,2 if idx>=30 else int(exam),int(lesion),*[ptr(a) for a in [jobs,genes,inputs['targets'],inputs['order'],inputs['eps'],*data.values()]])
    data['jobs']=jobs
    audit(data,n,idx,exam,inputs)
    return data
def p99(ns):
    return float(np.quantile(ns,.99)/1e6)
def audit(data,n,idx,exam,feed):
    m,x,ns=[data[k] for k in ('metrics','series','ns')]
    assert np.isfinite(m).all() and np.isfinite(x).all() and (ns>0).all()
    assert (abs(m[:,:,:3])<=1.00000001).all()
    assert (x[...,4]>=int(caps[idx]>0)).all() and (x[...,4]<=caps[idx]).all()
    assert (x[...,5]>=0).all()
    assert not m[:,:42,6].any()
    order=feed['order'][data['jobs'][:,3]]
    if exam:
        assert not x[:,9100:11900,5].any()
        assert (x[:,9100:11900,4]==x[:,9099:9100,4]).all()
        if idx<4:
            assert (m[:,42:56,6]==(3+int(n>16))*600).all() and not m[:,56:,6].any()
            order=np.hstack([order]+[order[:,14:28]]*3)
        if 18<=idx<22:assert not x[:,:,5].any()
    assert np.array_equal(order,m[:,:,7])
    for l,r in slices(exam,idx):assert p99(ns[:,l:r])<20.
def slices(exam,idx):
    return [(0,4800),(4800,7500)] if not exam else [(0,7000),(7000,9100),(9100,11900)]+([(11900,14000),(14000,16100),(16100,18200)] if idx<4 else [])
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
    for i in range(len(arms) if exam else 4):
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
    u=(vals[...,:12,0].sum(-1)*400+vals[...,12:,0].sum(-1)*150)/7500.
    k1,k2=[breakdown(v[...,1],v[...,7])[...,3] for v in (vals[...,:12,:],vals[...,12:,:])]
    scores=(u**3*(.3*k1+.7*k2)).reshape(4,2,8,16).mean((1,3))
    return scores,scores.argmax(1)
def champions(g,tag):
    lib=compilelib('tests',tag)
    lib.silent.restype=ct.c_double
    report=[]
    for n in [16,20,24]:
        data=np.load('raw/math.npz')[f'x{n}'].astype('d')
        for a in range(4):
            def run(y,audit=0):
                out=np.zeros((500,32))
                lib.trace(n,a,audit,ptr(g[a]),ptr(y),ptr(out),16)
                assert np.isfinite(out).all()
                return out
            base=run(data,1)
            rng=np.random.default_rng(n+721)
            for _ in range(48):
                y=data.copy();p=rng.permutation(n);q=rng.permutation(8)
                for k in range(4):y[:,k*n:k*n+n]=data[:,k*n+p]
                y[:,107:107+n]=data[:,107+p]
                y[:,4*n+3:4*n+11]=data[:,4*n+3+q]
                assert np.array_equal(run(y)[:,:n],base[:,p])
            spread=np.ptp([lib.silent(a,ptr(g[a]),k) for k in [4,8,16,32]])
            assert spread<1e-10
            err=0.
            for s in [.1,10]:
                y=data.copy();y[:,4*n:4*n+3]*=s;y[:,131:]*=s
                out=run(y)
                for sl in [slice(25,26),slice(26,29),slice(29,32)]:
                    err=max(err,np.linalg.norm(out[:,sl]-base[:,sl])/np.linalg.norm(base[:,sl]))
            assert err<.01
            report.append(dict(arm=arms[a],channels=n,spread=spread,perm=0,v=0,scale=err))
    return report
def health():
    check('initial','native','training')
    panel=np.load('raw/evolution.npz')['candidates'].reshape(4,8,64)
    lib=compilelib('native','health')
    scores,w=select(collect(lib,False,expand(panel.reshape(32,64))))
    champ=panel[np.arange(4),w].copy()
    dump('results/selection.json',dict(scores=scores.tolist(),selected=w.tolist(),gates=champions(expand(champ),'hard')))
    np.savez_compressed('raw/champions.npz',dna=champ)
    seal('champion',['raw/champions.npz','results/selection.json'])
    Path('LOCK.md').write_text('# S2-H2 四冠冻结\n\n'+utc()+' UTC，零起始候选编号，按两手和 16 种子平均适应度取首。每冠 64 个 float32，工程门通过。读回、干预、配对及统计按 LOCK.initial.md 和 native.sha256。\n\n'+'\n'.join(f'- {arms[i]} 候选 {k}，适应度 {scores[i,k]:.9f}，DNA SHA256 `{hashlib.sha256(champ[i].tobytes()).hexdigest()}`' for i,k in enumerate(w))+'\n')
    seal('frozen',['LOCK.md','initial.sha256','training.sha256','native.sha256','champion.sha256','sealed_blind.sha256',*sorted(Path('raw').glob('val*.npz'))])
    for f in ['LOCK.md','champion.sha256','frozen.sha256','raw/champions.npz','results/selection.json']:Path(f).chmod(0o444)
def blind():
    check('initial','training','native','champion','frozen','sealed_blind')
    lib=compilelib('native','blind')
    collect(lib,True,expand(np.load('raw/champions.npz')['dna']))
    seal('blind',sorted(Path('raw').glob('blind*.npz')))
if __name__=='__main__':
    import sys
    {'health':health,'blind':blind}[sys.argv[1]]()
