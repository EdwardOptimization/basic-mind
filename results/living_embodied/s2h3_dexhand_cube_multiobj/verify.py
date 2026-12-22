"""Run with python3 -B verify.py. Rebuild, then replay using frozen inputs."""
import os,sys
from pathlib import Path
root=Path(__file__).resolve().parent
os.chdir(root)
import runtime
venv=root.parents[2]/'.venvs/gpu_physics'
if Path(sys.prefix).resolve()!=venv.resolve():
    os.execv(str(venv/'bin/python3'),[str(venv/'bin/python3'),'-B','-u',str(root/'verify.py')])
if not __debug__:raise RuntimeError('assertions required')
from pipeline import *
import pre,analysis
def replay_pgpe(stop=120):
    pg=PGPE()
    log=json.loads(Path('results/timing.json').read_text())
    rows=list(csv.DictReader(open('results/evolution.csv')))
    if stop==120:
        assert len(rows)==960 and len(log['gens'])==120 and log['evolution_s']<=7980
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
            h=f['hist'];sg=f['segments'];mean=f['mean']
        assert sg.shape==(2,4,2,1024,30) and np.max(abs(sg))<=1.00001 and ((h[...,0]>=0)&(h[...,0]<=1)).all()
        s=schedule(88000+g)
        for start,end,j in [(0,12,1),(12,30,5)]:
            xyz=np.stack([sg[...,start:end][...,s[start:end]%3==k].mean(-1) for k in range(3)],-1)
            assert np.allclose(xyz,h[...,j:j+3],rtol=0,atol=1e-14)
            sc=(np.maximum(0,xyz)+.05).prod(-1)**(1/3)-.05
            assert np.allclose(sc,h[...,j+3],rtol=0,atol=1e-14)
        scores=fitness(h)
        pg.draw(g);pg.update(g,scores)
        assert pg.mean.tobytes()==mean.tobytes()
        means.append(mean)
        for a,r in np.ndindex(4,2):
            row=rows[(g-1)*8+2*a+r]
            assert (int(row['gen']),row['arm'],int(row['rep']))==(g,arms[a],r)
            avg=h[:,a,r].mean((0,1))
            assert np.allclose(list(map(float,list(row.values())[3:-1])),[*avg,.3*avg[4]+.7*avg[8],scores[a,r].mean(),scores[a,r].max()],atol=1e-14,rtol=0)
    if stop<120:return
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
    import audit_gpu,reference
    from gate_audit.check import evidence
    print('Gate record',evidence())
    subprocess.run(['sha256sum','--quiet','-c','native.sha256'],cwd='gate_audit',check=True)
    subprocess.run(['sha256sum','--quiet','-c','attempt1.manifest'],cwd='attempt1',check=True)
    gates.init()
    original=np.load('raw/math.npz')
    other=np.load('raw/champion_math.npz')
    work=root/'tmp'/'audit'
    (work/'raw').mkdir(exist_ok=True,parents=True)
    (work/'results').mkdir(exist_ok=True)
    import warp_reference,precision
    assert precision.generate()==Path('warp_reference.py').read_text()
    for tag,source,brain in [('gate0_champs',original,gates.Brain),('fp64_champs',other,warp_reference.Brain),('fp64_initial_input',original,warp_reference.Brain)]:
        gates.fixture=lambda n:source['x'+str(n)].copy()
        gates.Brain=brain
        os.chdir(work)
        try:gates.check(dna,tag)
        finally:os.chdir(root)
        with np.load(work/'raw'/(tag+'.npz')) as f:compare('raw/'+tag+'.npz',dict(f))
    for e in [1,2]:collect(lib,e,dna,True)
    data,cut,rows=analysis.analyze(True)
    alt=analysis.table(data,cut,wilcoxon)
    prev=0.
    for i,r in enumerate(sorted(alt,key=lambda q:q['p_exact'])):
        prev=min(1.,max(prev,r['p_exact']*(len(alt)-i)))
        assert prev==r['p_holm']
    assert rows==alt
    print('PASS',pre.read('counts'))
if __name__=='__main__':verify()
