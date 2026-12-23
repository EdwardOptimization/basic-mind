import runtime
from pgpe import *
from streams import schedule,basis,breakdown
import ctypes as ct,itertools,hashlib
from hands import objects
from anchor import anchor,SHA
arms='ABCDZ'
hands=[16,20,24]
cube=objects[1]
def check(*names):
    for name in names:subprocess.run(['sha256sum','--quiet','-c',name+'.sha256'],check=True)
def seal(name,paths):
    with open(name+'.sha256','x') as f:subprocess.run(['sha256sum',*paths],check=True,stdout=f)
    Path(name+'.sha256').chmod(0o444)
def dump(path,d):
    Path(path).write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def rebuild(tag):
    subprocess.run(['bash','build.sh','native',tag],check=True)
    return ct.CDLL(str(runtime.ROOT/'tmp'/f'{tag}.so'))
def unlock():
    assert Path('LOCK.md').is_file()
    check('initial','native','training','champion','frozen')
    check('sealed_blind')
    if Path('axes.sha256').is_file():check('axes')
def inputs(exam):
    targets=basis.copy()
    if exam:
        unlock()
        if exam==1:
            check('axes')
            targets=__import__('blind_axes').generate()
            assert targets.shape==(14,3) and np.array_equal(targets[:6],basis)
            assert np.allclose(np.abs(targets[6:]),1/np.sqrt(3)) and len(np.unique(targets,axis=0))==14
    seeds=range(8501,8533) if exam else range(8601,8617)
    orders=[];noise=[];masks=[]
    for i,s in enumerate(seeds):
        r=np.random.default_rng(s)
        orders.append(([i%6] if exam==2 else np.concatenate([r.permutation(14) for _ in range(3)])) if exam else schedule(s))
        noise.append(r.standard_normal((9100,24)))
        masks.append([sum(1<<int(j) for j in r.choice(n,3+(n>16),replace=False)) if exam==2 else 0 for n in hands])
    return dict(targets=targets,order=np.array(orders,'i'),noise=np.array(noise),mask=np.array(masks,'i'),seeds=np.array(seeds))
def cases(exam):
    for a in range(5 if exam else 4):
        for n in hands[:3 if exam else 2]:
            for o in ([cube] if exam==2 else objects+['UnseenBlock'] if exam else objects[:1] if a%2==0 else objects[1:]):
                if not exam:
                    for c in range(8):yield a,n,o,16,0,c
                else:
                    yield a,n,o,16,0,-1
                    if exam==1 and o==cube:
                        for cap in [0,4,8,32]:yield a,n,o,cap,0,-1
                        for mode in range(1,4):yield a,n,o,16,mode,-1
def filename(exam,case):
    a,n,o,cap,mode,c=case
    return Path('raw')/f'{["health","blind","cut"][exam]}_{arms[a]}_{n}_{o}_{cap}_{mode}_{c}.npz'
def run(lib,feed,case,dna,exam):
    a,n,o,cap,mode,c=case
    assert exam or (n in [16,20] and o in (objects[:1] if a%2==0 else objects[1:]))
    path=('sealed/' if n==24 or o=='UnseenBlock' else 'raw/')+o+str(n)+'.xml'
    N,T=[(30,7500),(42,11900),(11,6000)][exam]
    W=len(feed['seeds'])
    jobs=np.array([[a,cap,mode,i,0,feed['mask'][i,hands.index(n)]] for i in range(W)],'i')
    data=dict(metrics=np.zeros((W,N,12)),series=np.zeros((W,T,7)),ns=np.zeros((W,T),'i'),sha=np.zeros((W,N,32),'uint8'))
    args=[jobs,dna,feed['targets'],feed['order'],feed['noise'],*data.values()]
    assert all(z.flags.c_contiguous for z in args) and dna.shape==(72,) and dna.dtype=='f'
    lib.evaluate(path.encode(),n,W,exam,int(o=='UnseenBlock'),*[ct.c_void_p(x.ctypes.data) for x in args])
    audit(data,case,exam,feed)
    return data
def audit(data,case,exam,feed):
    a,n,o,cap,mode,c=case
    m=data['metrics'];x=data['series']
    assert np.isfinite(m).all() and np.isfinite(x).all() and (data['ns']>=0).all()
    assert m[:,:,4].max()<=cap and (abs(m[:,:,1:3])<=1.000001).all()
    assert np.array_equal(m[:,:,7],np.broadcast_to(feed['order'],m[:,:,7].shape))
    checks=np.zeros_like(m[:,:,6])
    if exam==2:
        checks[:,[1,2,3,6,7,8]]=2000*(3+(n>16))
        assert not x[:,3500:,5].any()
    if exam==1:
        assert not x[:,9100:,5].any()
        if mode==1:assert not x[:,:,5].any()
    assert np.array_equal(checks,m[:,:,6])
    lo=0
    for j in range(m.shape[1]):
        L=int(m[0,j,8]);skip=0 if exam==2 or (exam==1 and j>=28) else 20 if L>=400 else 10
        goal=feed['targets'][m[:,j,7].astype(int),None,:]
        z=x[:,lo+skip:lo+L];w=z[:,:,:3];u=z[:,:,3]
        dot=(w*goal).sum(-1);v=(w*w).sum(-1);t=(goal*goal).sum(-1)
        K=(2*dot*u/(v+t+1e-8)).mean(1)
        C=(dot*u/np.sqrt(np.where(v>0,v*t,1))).mean(1)
        assert np.max(abs(m[:,j,:3]-np.stack([x[:,lo:lo+L,3].mean(1),K,C],1)))<1e-12
        assert np.array_equal(m[:,j,3],(K>=.2)&(C>=.5))
        lo+=L
    assert lo==x.shape[1]
    if exam==1:
        faces=x[:,9100:,6].reshape(-1,14,200)
        assert np.array_equal(faces[:,:,0],m[:,28:,9])
        assert (faces[:,:,0]==faces[:,:1,0]).all()
        assert (x[:,9100::200,:4]==x[:,9100:9101,:4]).all()
        valid=(m[:,28:,0]==1)
        # For retained trials a flip requires two distinct nonzero labels
        assert np.array_equal(((m[:,28:,11]>0)&valid),
            ((np.where(faces!=0,faces,4).min(2)<np.where(faces!=0,faces,-4).max(2))&valid))
    if exam==2:
        assert (x[:,1000,:4]==x[:,3500,:4]).all()
        assert all(int(mask).bit_count()==3+(n>16) for mask in feed['mask'][:,hands.index(n)])
def compare(path,d):
    with np.load(path) as old:
        assert set(old.files)==set(d)
        for k,v in d.items():
            if k!='ns':
                t=old[k]
                assert t.dtype==v.dtype and t.shape==v.shape and t.tobytes()==v.tobytes(),(path,k)
def collect(lib,exam,genes,replay=False):
    feed=inputs(exam)
    small={k:v for k,v in feed.items() if k!='noise'}
    path=Path(f'raw/input{exam}.npz')
    if replay:compare(path,small)
    else:np.savez_compressed(path,**small)
    results={}
    for case in cases(exam):
        a,n,o,cap,mode,c=case
        dna=genes[a] if exam else genes[a,c]
        path=filename(exam,case)
        t=time.monotonic()
        data=run(lib,feed,case,dna,exam)
        if replay:compare(path,data)
        else:np.savez_compressed(path,**data)
        results[case]=data['metrics']
        print(path,round(time.monotonic()-t,2),flush=True)
    return results
def select(results):
    scores=np.zeros((4,8))
    for (a,n,o,cap,mode,c),m in results.items():
        sc=[]
        for life in m:
            u=life[:,0]@life[:,8]/7500
            k1,k2=[breakdown(v[:,1],v[:,7])[-1] for v in [life[:12],life[12:]]]
            sc.append(u**3*(.3*k1+.7*k2))
        scores[a,c]+=np.mean(sc)/(2 if a%2==0 else 4)
    return scores,scores.argmax(1)
def health():
    check('initial','native','training')
    lib=rebuild('health')
    panel=np.load('raw/evolution.npz')['candidates'].reshape(4,8,64)
    scores,ids=select(collect(lib,0,expand(panel)))
    dna=panel[np.arange(4),ids]
    dump('results/selection.json',dict(scores=scores.tolist(),ids=ids.tolist()))
    np.savez_compressed('raw/champions.npz',dna=dna)
    for a,v in zip(arms[:4],dna):
        assert v.nbytes==256
        Path(f'raw/{a}.dna').write_bytes(v.tobytes())
    seal('champion',['raw/champions.npz','results/selection.json',*sorted(Path('raw').glob('*.dna'))])
    subprocess.run(['bash','build.sh','tests','gates'],check=True)
    import gates
    gates.init()
    gates.both(expand(dna),True)
    for stage in ['champion_math','fp64_champion_math']:
        with np.load('raw/math.npz') as orig,np.load('raw/'+stage+'.npz') as now:
            for n in hands:assert orig['x'+str(n)].tobytes()==now['x'+str(n)].tobytes()
    lock=['# S2-H3b 四冠冻结','',utc()+' UTC，健康种子 8601–8616，各臂取均分最高者。候选从 0 起，每重复按 g50、g70、g90、g51–90 最佳个体排列。固定夹具两精度工程门均通过。','']
    for a,i in enumerate(ids):
        lock.append(f'- {arms[a]} 候选 {i} 均分 {scores[a,i]:.10f}，256 B SHA-256 `{hashlib.sha256(dna[a].tobytes()).hexdigest()}`')
    lock.append(f'- Z 为 H2-D 原始 256 B，SHA-256 `{SHA}`')
    with open('LOCK.md','x') as f:f.write(chr(10).join(lock)+chr(10))
    Path('LOCK.md').chmod(0o444)
    seal('frozen',['LOCK.md','initial.sha256','native.sha256','training.sha256','champion.sha256','results/champion_math.json','raw/champion_math.npz','results/fp64_champion_math.json','raw/fp64_champion_math.npz','raw/input0.npz',*sorted(Path('raw').glob('health_*.npz'))])
    unlock()
def blind():
    unlock()
    import shutil
    if not Path('axes.sha256').exists():
        shutil.copyfile(runtime.ROOT.parent/'s2h3_dexhand_cube_multiobj/blind_axes.py','blind_axes.py')
        seal('axes',['blind_axes.py'])
    lib=rebuild('blind')
    dna=expand(np.vstack([np.load('raw/champions.npz')['dna'],anchor()]))
    for e in [1,2]:collect(lib,e,dna)
