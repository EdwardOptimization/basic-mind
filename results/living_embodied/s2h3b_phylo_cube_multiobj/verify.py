"""Run with python3 -B verify.py. Rebuild, then replay using frozen inputs."""
import os,sys
from pathlib import Path
root=Path(__file__).resolve().parent
os.chdir(root)
import runtime
venv=root.parents[2]/'.venvs/gpu_physics'
limits=dict(MALLOC_ARENA_MAX='2',OMP_THREAD_LIMIT='16')
if Path(sys.prefix).resolve()!=venv.resolve() or any(os.environ.get(k)!=v for k,v in limits.items()):
    assert __name__=='__main__'
    os.environ.update(limits)
    os.execv(str(venv/'bin/python3'),[str(venv/'bin/python3'),'-B','-u',str(root/'verify.py')])
if not __debug__:raise RuntimeError('assertions required')
from pipeline import *
import pre,analysis
def replay_pgpe(stop=90):
    pg=PGPE()
    assert np.array_equal(pack(pg.mean[2:]),np.broadcast_to(anchor(),(2,2,64)))
    assert (pg.sigma[:2]==.35).all() and (pg.sigma[2:]==.12).all()
    assert np.array_equal(pg.mean[0],pg.mean[1])
    log=json.loads(Path('results/timing.json').read_text())
    rows=list(csv.DictReader(open('results/evolution.csv')))
    if stop==90:
        assert len(rows)==720 and len(log['gens'])==90 and log['evolution_s']<=6600
    means=[]
    for g in range(1,stop+1):
        b=log['gens'][g-1]
        assert b['g']==g and sum(v['W'] for v in b['batch'])==16384 and len(b['batch'])==6
        assert {(v['n'],v['obj']) for v in b['batch']}==set(itertools.product([16,20],objects))
        for v in b['batch']:
            nc,nj,ov,bad,it=v['peaks']
            assert v['W']==(4096 if v['obj']=='Sphere' else 2048)
            assert nc<=24*v['W'] and nj<=160 and ov==bad==v['flags']==0 and it<24 and v['ticks']==7500
        with np.load(f'raw/g{g:02}.npz') as f:
            h=f['hist'];sg=f['segments'];mean=f['mean'];sigma=f['sigma']
        assert sg.shape==(2,4,2,1024,30) and np.max(abs(sg))<=1.00001 and ((h[...,0]>=0)&(h[...,0]<=1)).all()
        s=schedule(188000+g)
        for start,end,j in [(0,12,1),(12,30,5)]:
            xyz=np.stack([sg[...,start:end][...,s[start:end]%3==k].mean(-1) for k in range(3)],-1)
            assert np.allclose(xyz,h[...,j:j+3],rtol=0,atol=1e-14)
            sc=(np.maximum(0,xyz)+.05).prod(-1)**(1/3)-.05
            assert np.allclose(sc,h[...,j+3],rtol=0,atol=1e-14)
        scores=fitness(h)
        pg.draw(g)
        old=pg.sigma.copy()
        pg.update(g,scores)
        assert pg.sigma.tobytes()==sigma.tobytes()
        for a,r in np.ndindex(4,2):
            y=scores[a,r]
            v=(y.reshape(2,512).mean(0)-y.mean())/max(y.std(),1e-12)
            inc=np.mean(v[:,None]*(pg.z[r]**2-1),axis=0)
            bounds=(.08,.55) if a<2 else (.04,.35)
            assert np.allclose(sigma[a,r],np.clip(old[a,r]*(1+.4*inc),*bounds),rtol=0,atol=2e-15)
        assert pg.mean.tobytes()==mean.tobytes()
        means.append(mean)
        for a,r in np.ndindex(4,2):
            row=rows[(g-1)*8+2*a+r]
            assert (int(row['gen']),row['arm'],int(row['rep']))==(g,arms[a],r)
            avg=h[:,a,r].mean((0,1))
            assert np.allclose(list(map(float,list(row.values())[3:-1])),[*avg,.3*avg[4]+.7*avg[8],scores[a,r].mean(),scores[a,r].max()],atol=1e-14,rtol=0)
    if stop<90:return
    compare('raw/evolution.npz',dict(means=np.array(means),candidates=pack(pg.panel),origin=pg.origin))
    return expand(pack(pg.panel).reshape(4,8,64))
def wilcoxon(x):
    # Integer coefficients for the exact signed-rank null, with midranks and zero deletion.
    z=sorted((abs(t),t>0) for t in x if t)
    poly=[1];a=b=i=0
    while i<len(z):
        j=i+1
        while j<len(z) and z[j][0]==z[i][0]:j+=1
        r=i+j+1
        for _,up in z[i:j]:
            if up:a+=r
            else:b+=r
            poly.extend([0]*r)
            for k in range(len(poly)-1,r-1,-1):poly[k]+=poly[k-r]
        i=j
    return i,a/2,b/2,min(1.,2*sum(poly[:min(a,b)+1])/2**i)
def verify():
    unlock()
    if Path('checksums.sha256').exists():check('checksums')
    assert pre.check()==pre.read('gate0')
    panel=replay_pgpe()
    lib=rebuild('replay')
    sc,ids=select(collect(lib,0,panel,True))
    assert dict(scores=sc.tolist(),ids=ids.tolist())==pre.read('selection')
    dna=panel[np.arange(4),ids]
    compare('raw/champions.npz',dict(dna=pack(dna)))
    for arm,v in zip(arms,pack(dna)):assert Path('raw/'+arm+'.dna').read_bytes()==v.tobytes()
    subprocess.run(['bash','build.sh','tests','gates'],check=True)
    import gates
    import warp_reference,precision
    assert precision.generate()==Path('warp_reference.py').read_text()
    gates.init()
    work=root/'tmp'/'audit'
    (work/'raw').mkdir(exist_ok=True,parents=True)
    (work/'results').mkdir(exist_ok=True)
    with np.load(root/'raw/math.npz') as fixture:
        brain32=gates.Brain
        for stage,genes in [('math',expand(pack(PGPE().mean[:,0]))),('champion_math',dna)]:
            for prefix,brain in [('',brain32),('fp64_',warp_reference.Brain)]:
                tag=prefix+stage
                gates.Brain=brain
                os.chdir(work)
                try:gates.check(genes,tag,fixture)
                finally:os.chdir(root)
                with np.load(work/'raw'/(tag+'.npz')) as f:compare('raw/'+tag+'.npz',dict(f))
                assert (work/'results'/(tag+'.json')).read_bytes()==Path('results',tag+'.json').read_bytes()
    from physics import injury
    assert [injury(n) for n in (16,20)]==pre.read('injury')
    genes=np.vstack([dna,expand(anchor())])
    for e in [1,2]:collect(lib,e,genes,True)
    data,cut,rows=analysis.analyze(True)
    alt=analysis.table(data,cut,wilcoxon)
    prev=0.
    for i,r in enumerate(sorted(alt,key=lambda q:q['p_exact'])):
        prev=min(1.,max(prev,r['p_exact']*(len(alt)-i)))
        assert prev==r['p_holm']
    assert rows==alt
    assert len(alt)==(30*9+5*20)*4
    print('PASS',pre.read('counts'))
if __name__=='__main__':verify()
