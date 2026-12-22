"""Offline audit. Rebuild C++, regenerate PGPE and paired statistics, replay all lives."""
import os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
import runtime
venv=ROOT.parents[2]/'.venvs/gpu_physics'
if Path(sys.prefix)!=venv:
    os.execv(str(venv/'bin/python3'),[str(venv/'bin/python3'),'-B',str(ROOT/'verify.py'),*sys.argv[1:]])
assert __debug__
from analysis import *
from collections import Counter
from train import PGPE

def replay_pgpe(n=75):
    pg=PGPE()
    mean=pg.mean.copy()
    m=np.zeros_like(mean);v=m.copy()
    panel=np.zeros((4,2,4,72),'f')
    best=np.full((4,2),-np.inf);where=np.zeros((4,2,2),'i')
    logs=rows('results/evolution.csv')
    for g in range(1,n+1):
        with np.load(f'raw/gen{g:02d}.npz') as z:
            u,x,y,active=np.moveaxis(z['hist'].astype('d'),-1,0)
            assert u.shape==(4,2,1024,2) and ((u>=0)&(u<=1)).all()
            assert (np.abs(x)<=1).all() and (np.abs(y)<=1).all()
            assert (active[:2]==8).all() and (active[2:]<=16).all() and (active>=1).all()
            assert not z['audit'][:,[3,5]].any()
            score=(u*np.maximum(.3*x+.7*y,0)).mean(3)
            dna=pg.draw(g)
            assert np.array_equal(pg.z[:,:,:512],-pg.z[:,:,512:])
            grad=np.empty_like(m)
            for a,r in np.ndindex(4,2):
                vals=score[a,r];sv=np.sort(vals)
                ranks=(np.searchsorted(sv,vals)+np.searchsorted(sv,vals,'right')-1)*.5/1023-.5
                grad[a,r]=ranks@pg.z[a,r]/1024
                i=vals.argmax()
                if g>=46 and vals[i]>best[a,r]:
                    panel[a,r,3]=dna[a,r,i];best[a,r]=vals[i];where[a,r]=g,i
                row=logs[(g-1)*8+a*2+r]
                assert row['arm']==ARMS[a] and int(row['generation'])==g and int(row['rep'])==r
                assert abs(float(row['mean'])-vals.mean())<1e-14
                for name,stat in zip(['U','K_p1','K_p2','active'],[u,x,y,active]):
                    assert abs(float(row[name])-stat[a,r].mean())<1e-12
            m=.9*m+.1*grad;v=.999*v+.001*grad**2
            mean+=.08*m/(1-.9**g)/(np.sqrt(v/(1-.999**g))+1e-8)
            assert mean.tobytes()==z['mean'].tobytes(),g
            pg.mean[:]=mean
            if g in (55,65,75):panel[:,:,g//10-5]=mean
    if n==75:
        p=np.load('raw/panel.npz')
        assert np.array_equal(where,p['origin']) and np.array_equal(panel,p['dna'])
    return panel
@lru_cache(None)
def null(weights):
    c=Counter({0:1})
    for v in weights:
        plus=Counter({k+v:n for k,n in c.items()})
        c.update(plus)
    return c
def exact(d):
    x=[v for v in d if v!=0]
    ranks=[sum((int(abs(w)<abs(v))+int(abs(w)<=abs(v))) for w in x)+1 for v in x]
    pos=sum(r for r,v in zip(ranks,x) if v>0)
    w=min(pos,sum(ranks)-pos)
    tail=sum(n for k,n in null(tuple(sorted(ranks))).items() if k<=w)
    return len(x),w*.5,min(1.,tail*2/(2**len(x)))
def audit_stats():
    data=collect()
    for name,sets in data.items():
        for b,body in enumerate(BODIES):
            x=sets[b]
            with np.load(f'raw/blind_{body}_{name}.npz') as src:
                tr=src['trace']
            for j,(start,L) in enumerate([(0,375),(12000,125),(16000,200)]):
                s=tr[:,start:start+32*L].reshape(32,32,L,3)
                bouts=x[:,32*j:32*j+32]
                assert np.array_equal(s[:,:,-1,0],bouts[:,:,6])
                assert np.allclose(s[:,:,20:,2].mean(2),bouts[:,:,1],rtol=0,atol=1e-13)
                assert np.allclose(s[:,:,:,1].sum(2),bouts[:,:,5],rtol=1e-13,atol=1e-13)
    tab=statistics(data,test=exact)
    csvrows=rows('results/paired_holm.csv')
    assert len(tab)==len(csvrows)
    last=0.
    for i,(actual,saved) in enumerate(sorted(zip(tab,csvrows),key=lambda z:z[0][9])):
        last=min(1.,max(last,(len(tab)-i)*actual[9]))
        assert last==actual[10]
        assert list(map(str,actual))==list(saved.values())
    return len(tab)
def main():
    permit();check('body')
    if Path('checksums.sha256').exists():check('checksums')
    panel=replay_pgpe()
    lib=build('recompiled')
    score=select(lib,panel,True)
    win=score.mean((2,3))[:,:,3].argmax(1)
    champ=np.load('raw/champions.npz')
    assert np.array_equal(win,champ['index'])
    for a,j in enumerate(win):
        payload=np.load('raw/'+ARMS[a]+'.npz')['payload']
        assert payload.nbytes==252+4*int(a>=2)
        assert np.array_equal(payload,panel[a].reshape(8,72)[j,indices(a)])
        assert np.array_equal(unpack(a,payload),champ['dna'][a])
    from review import stable,review
    corrected=stable('recompiled_ordered')
    review(corrected,True)
    blind(corrected,True)
    tests=audit_stats()
    worst=0.;checks=0;phases=0
    for path in [*Path('raw').glob('blind*.npz'),*Path('raw').glob('selection*.npz'),*Path('raw').glob('ordered*.npz')]:
        with np.load(path) as f:
            worst=max(worst,float(np.percentile(f['time_us'],99)))
            checks+=int(f['bouts'][:,:,9].sum())
            phases+=f['sha'].size//32
    assert checks==6*32*3*48000 and phases==2048*2+len(ALL)*3*32*3
    result=dict(pgpe=75,training_lives=75*16384,selection=1024,ordered_validation=1024,blind=len(ALL)*3*32,phase_hashes=phases,
                torque_checks=checks,max_torque=0.,slowest_batch_p99_us=worst,holm=tests,passed=True)
    if not Path('results/audit.json').exists():dump('results/audit.json',result)
    else:assert result==json.loads(Path('results/audit.json').read_text())
    print('PASS',result)
if __name__=='__main__':main()
