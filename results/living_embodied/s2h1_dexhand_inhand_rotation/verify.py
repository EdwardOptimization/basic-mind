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
import pre,physics,pgpe,neutral,analysis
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
        assert neutral.static(n)==pre.read('neutral')[str(n)]['rest']
        with np.load(f'raw/shake{n}.npz') as d:
            k=np.array([neutral.score(w,neutral.train_go(2200+i)) for i,w in enumerate(d['omega'])])
            assert np.array_equal(k,d['k'])
    with np.load('raw/math.npz') as f:
        assert np.array_equal(f['dna'],expand(pack(PGPE().mean[:,0])))
        dna=f['dna'];report=champions(dna,'pre_math')
        lib=compilelib('tests','check_math')
        for i,n in enumerate([16,20,24]):
            for a in range(4):
                data=f[f'x{n}'].astype('d')
                out=np.zeros((500,32))
                lib.trace(n,a,1,ptr(dna[a]),ptr(data),ptr(out),16)
                assert np.array_equal(out,f[f'cpu{n}'][a])
                err=abs(out[:,:n]-f[f'gpu{n}'][a]).max()
                assert err==pre.read('math')[i*4+a]['max_action']<1e-5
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
        assert history.shape==(75,2,4,2,1024,4)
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
        scores=(u**3*np.maximum(0,.3*k+.7*x[...,2])).mean(0)
        p.z[...,np.setdiff1d(np.arange(72),live)]=0
        grad=np.empty_like(mu)
        for a,r in np.ndindex(4,2):
            y=scores[a,r]
            s=np.sort(y)
            rank=(s.searchsorted(y)+s.searchsorted(y,side='right')-1)/2
            grad[a,r]=(rank/1023-.5)@p.z[a,r]/1024
            j=int(y.argmax())
            if t>=46 and y[j]>best[a,r]:
                panel[a,r,3]=dna[a,r,j];best[a,r]=y[j];origin[a,r]=[t,j]
            row=table[8*(t-1)+2*a+r]
            assert int(row["gen"])==t and row["arm"]==arms[a] and int(row["rep"])==r
            avg=x[:,a,r].mean((0,1))
            assert np.array_equal(avg,[float(row[h]) for h in ("U","K_p1","K_p2","active")])
            assert float(row["signed"])==.3*avg[1]+.7*avg[2]
            assert float(row['score'])==scores[a,r].mean() and float(row['best'])==scores[a,r].max()
        first=.9*first+.1*grad
        second=.999*second+.001*grad**2
        mu+=.08*first/(1-.9**t)/(np.sqrt(second/(1-.999**t))+1e-8)
        assert mu.tobytes()==stored.tobytes(),t
        if t in (55,65,75):panel[:,:,t//10-5]=mu
    if limit==75:
        assert pack(panel).tobytes()==e['candidates'].tobytes() and np.array_equal(origin,e['origin'])
        return np.ascontiguousarray(panel.reshape(4,8,72))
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
    assert d==pre.read('analysis') and d['max_life_p99_ms']<20
    return d
def recompute(raw,exam):
    feed=inputs(exam)
    for (i,n),metrics in raw.items():
        with np.load(filename(exam,n,i)) as data:
            s=data['series']
        t=0
        for j,m in enumerate(metrics.transpose(1,0,2)):
            L=int(m[0,8]);cut={500:20,150:10,200:0}[L]
            x=s[:,t:t+L];t+=L
            w=x[:,cut:,:3];up=x[:,cut:,3]
            z=feed['targets'][m[:,7].astype(int)][:,None]
            v2=(w*w).sum(-1);z2=(z*z).sum(-1)
            dot=(w*z).sum(-1)*up
            k=(2*dot/(v2+z2+1e-8)).mean(1)
            cs=np.divide(dot,np.sqrt(v2*z2),where=v2>0,out=np.zeros_like(dot)).mean(1)
            calc=np.stack([x[:,:,3].mean(1),k,cs,((k>=.2)&(cs>=.5)),x[:,-1,4],x[:,:,5].sum(1)],axis=1)
            np.testing.assert_allclose(calc,m[:,:6],atol=1e-13,rtol=1e-12)
        assert t==s.shape[1]
def main():
    start=time.monotonic()
    check('initial','retry','training','native','champion','frozen','blind','hand24')
    gates()
    pool=replay()
    lib=compilelib('native','independent')
    val=collect(lib,False,pool,True)
    recompute(val,False)
    scores,idx=select(val)
    selection=pre.read('selection')
    assert scores.tolist()==selection['scores'] and idx.tolist()==selection['selected']
    g=expand(np.load('raw/champions.npz')['dna'])
    assert g.tobytes()==pool[np.arange(4),idx].tobytes()
    assert champions(g,'champ_again')==selection['gates']
    blind_data=collect(lib,True,g,True)
    recompute(blind_data,True)
    result=independent_holm()
    print('PASS',result,flush=True)
    path='results/verification.json'
    if not Path(path).exists():
        dump(path,dict(status='PASS',seconds=time.monotonic()-start,finish=utc(),pgpe=75,**result))
if __name__=='__main__':main()
