"""Rebuild, replay, then check exact paired statistics separately with integer arithmetic."""
import os,sys
from pathlib import Path
root=Path(__file__).resolve().parent
os.chdir(root)
import runtime
venv=root.parents[2]/'.venvs/gpu_physics'
if Path(sys.prefix).resolve()!=venv.resolve():
    os.execv(str(venv/'bin/python3'),[str(venv/'bin/python3'),'-B','-u',str(root/'verify.py')])
assert __debug__
from pipeline import *
import pre,physics,pgpe,recruit,analysis
from collections import Counter
def gates():
    pre.check()
    for n in (16,20):
        log=physics.native(n)
        compare(f'raw/native{n}.npz',dict(log=log,stim=physics.stimulus(n)))
        assert pre.read('native'+str(n))['injury']==physics.injury(n)
        for k in ['native','fusedwarp']:
            arr=np.load(f'raw/{k}{n}.npz')['log']
            assert pre.read(k+str(n))['streams']==physics.stats(arr)
    lib=compilelib('tests','recheck')
    m,raw,cases=tests(recruit.genes(),lib)
    with np.load('raw/math.npz') as f:
        for key,val in raw.items():assert val.tobytes()==f[key].tobytes()
        for n in (16,20,24):
            y=f[f'gpu{n}']
            x=raw[f'cpu{n}']
            assert np.max(abs(y[:,:,:n]-x[:,:,:n]))<1e-5 and np.array_equal(y[:,:,n],x[:,:,37])
    rec,saved=recruit.recruit(lib)
    compare('raw/recruit.npz',saved)
    assert rec==pre.read('recruit')
def replay(limit=75):
    p=pgpe.PGPE()
    mu=p.mean.copy()
    first=np.zeros_like(mu);second=first.copy()
    panel=np.zeros((4,2,4,72),'f')
    origin=np.zeros((4,2,2),int)
    best=np.full((4,2),-np.inf)
    if limit==75:
        e=np.load('raw/evolution.npz')
        history,means=e['hist'],e['means']
        assert history.shape==(75,2,4,2,1024,3)
    log=pre.read('timing')['gens']
    table=list(csv.DictReader(open('results/evolution.csv')))
    for t in range(1,limit+1):
        with np.load(f'raw/g{t:02}.npz') as f:
            x=f['hist'];stored=f['mean']
        if limit==75:
            assert x.tobytes()==history[t-1].tobytes() and stored.tobytes()==means[t-1].tobytes()
        assert np.isfinite(x).all()
        assert log[t-1]['g']==t and [q['n'] for q in log[t-1]['batch']]==[16,20]
        for q in log[t-1]['batch']:assert q['ticks']==9000 and not any(q['peaks'][2:]+[q['flags']])
        p.mean=mu.copy()
        dna=p.draw(t)
        assert np.array_equal(p.z[:,:,:512],-p.z[:,:,512:])
        u,k=x[...,0].astype(float),x[...,1].astype(float)
        scores=(u*k).mean(axis=0)
        grad=np.empty_like(mu)
        for a,r in np.ndindex(4,2):
            y=scores[a,r]
            s=np.sort(y)
            rank=(s.searchsorted(y)+s.searchsorted(y,side='right')-1)/2
            grad[a,r]=(rank/1023-.5)@p.z[a,r]/1024
            j=int(y.argmax())
            if t>=46 and y[j]>best[a,r]:
                panel[a,r,3]=dna[a,r,j];best[a,r]=y[j];origin[a,r]=[t,j]
            row=table[4*(t-1)+a]
            assert float(row['score'])==scores[a].mean() and float(row['best'])==scores[a].max()
        first=.9*first+.1*grad
        second=.999*second+.001*grad**2
        mu+=.08*first/(1-.9**t)/(np.sqrt(second/(1-.999**t))+1e-8)
        assert mu.tobytes()==stored.tobytes(),t
        if t in (55,65,75):panel[:,:,t//10-5]=mu
    if limit==75:
        assert panel.tobytes()==e['candidates'].tobytes() and np.array_equal(origin,e['origin'])
        return panel.reshape(4,8,72)
def independent_holm():
    import scipy.stats as ss
    saved=list(csv.DictReader(open('results/paired_holm.csv')))
    orig=analysis.exact
    def second(d):
        nonzero=d[d!=0]
        ranks=np.rint(ss.rankdata(abs(nonzero))*2).astype(int)
        w=sum(int(x) for x in ranks[nonzero>0])
        v=int(sum(ranks))-w
        freq=[1]+[0]*min(w,v)
        for x in ranks:
            for k in range(len(freq)-1,x-1,-1):freq[k]+=freq[k-x]
        return len(ranks),w/2,v/2,min(1.,sum(freq)*2./(1<<len(ranks)))
    analysis.exact=second
    try:d=analysis.analyze(True)
    finally:analysis.exact=orig
    p=np.array([float(r['p_exact']) for r in saved])
    sort=p.argsort()
    adjust=np.minimum(1,np.maximum.accumulate(p[sort]*np.arange(len(p),0,-1)))
    assert np.array_equal(adjust,np.array([float(saved[i]['p_holm']) for i in sort]))
    assert d==pre.read('audit') and d['worst_life']<20
    return d
def main():
    start=time.monotonic()
    check('initial','native','champion','frozen','blind','hand24')
    gates()
    pool=replay()
    lib=compilelib('native','independent')
    val=collect(lib,False,pool,True)
    scores,idx=select(val)
    assert scores.tolist()==pre.read('selection')['scores'] and idx.tolist()==pre.read('selection')['winners']
    g=champions()
    assert g.tobytes()==pool[np.arange(4),idx].tobytes()
    gate,raw=champion_gate(g,'champ_again')
    assert gate==pre.read('champion_gate')
    compare('raw/champ_gate.npz',raw)
    collect(lib,True,g,True)
    result=independent_holm()
    print('PASS',result,flush=True)
    path='results/verification.json'
    if not Path(path).exists():
        dump(path,dict(status='PASS',seconds=time.monotonic()-start,finish=utc(),pgpe=75,**result))
if __name__=='__main__':main()
