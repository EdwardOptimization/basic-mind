"""Full independent S2-I0 replay. Use the designated runtime even with system python3."""
import os,sys
from pathlib import Path
base=Path(__file__).resolve().parent
os.chdir(base)
py='/home/quyaonan/workspace/basic_mind/.venvs/gpu_physics/bin/python'
if sys.executable!=py:
    os.execv(py,[py,'-Bu','verify.py'])
import runtime,subprocess,csv,json,hashlib
from datetime import datetime
import numpy as np
import pipeline as p
import analysis as a
from train import PGPE

def rows(name):return list(csv.DictReader(open('results/'+name+'.csv')))
def bits(x,y):
    assert x.shape==y.shape and x.dtype==y.dtype and x.tobytes()==y.tobytes()
def pgpe():
    e=np.load('raw/evolution.npz')
    hist,means=e['hist'],e['means']
    log=a.read('timing')
    assert len(log['gens'])==75 and 'RTX 5080' in log['device']
    assert hist.shape==(75,4,4,2,256,2,4) and np.isfinite(hist).all()
    assert np.all(hist[...,3]>=.7) and np.all(hist[...,2]>=0)
    pg=PGPE()
    bits(pg.mean,np.load('raw/gen0.npy'))
    bits(pg.mean,np.broadcast_to(pg.mean[:1],pg.mean.shape))
    for w in pg.mean[0,:,56:60]:
        q=2*np.tanh(w.reshape(2,2)/2)
        assert np.allclose(q.T@q,np.eye(2)*1.25**2,atol=1e-14,rtol=0)
    evolution=rows('evolution')
    assert len(evolution)==600
    for g,(h,info) in enumerate(zip(hist,log['gens']),1):
        assert info['gen']==g and info['L']==180
        assert info['torque_checks']==([65536,32768] if g in (1,75) else [])
        for body,n in [('quad',12288),('crawler',4096)]:
            z=info[body]
            assert z[0]==n and z[3:6]==[0]*3 and z[1]<=n*6 and z[2]<=(48 if body=='quad' else 40)
        pg.draw(g)
        assert (pg.z==pg.z[0:1]).all() and (pg.z[:,:,:128]==-pg.z[:,:,128:]).all()
        u,k,s,t=np.moveaxis(h.astype('d'),-1,0)
        k2=k.copy()
        k2[:,1::2]/=t[:,1::2]
        y=(2*u+2*k2).mean((0,4))
        for i,r in np.ndindex(4,2):
            row=evolution[(g-1)*8+2*i+r]
            assert row['arm']=='ABCD'[i] and int(row['gen'])==g and int(row['rep'])==r
            assert int(row['champion_draw'])==y[i,r].argmax()
            for key,val in [('mean',y[i,r].mean()),('best',y[i,r].max()),('U',u[:,i,r].mean()),
                            ('K',k[:,i,r].mean()),('ATP',t[:,i,r].mean()),('ATP_active',(t[:,i,r]-.70).mean())]:
                assert abs(float(row[key])-val)<1e-12
        pg.update(g,y)
        bits(pg.mean,means[g-1])
    bits(pg.origin,e['origin'])
    bits(pg.panel,e['candidates'])
    print('PGPE PASS 75 generations / 1,228,800 stored outcomes / all candidate bytes')
def selection(scores):
    v=scores[...,1].copy()
    v[1::2]/=scores[1::2,...,4]
    fitness=(2*scores[...,0]+2*v).mean((-2,-1))
    assert scores.shape==(4,8,8,4,5) and scores[...,4].min()>=.7
    lock=Path('LOCK.md').read_text()
    lines=rows('selection')
    assert len(lines)==32
    for i,j in np.ndindex(4,8):
        row=lines[8*i+j]
        assert int(row['index'])==j and row['arm']=='ABCD'[i] and float(row['score'])==fitness[i,j]
        assert int(row['frozen'])==int(j==fitness[i].argmax())
        if int(row['frozen']):
            gene=p.loadgenes()[i]
            bits(gene,p.panel()[i,j])
            assert f"- {'ABCD'[i]} {j} {fitness[i,j]:.12g} `{p.digest(gene)}`" in lock
def native(exam):
    name='blind' if exam else 'selection'
    genes=p.blindgenes() if exam else p.panel()
    s,r,b,stats,traces,series=p.run(p.compile_native('verify_'+name),exam,genes)
    z=np.load('raw/'+name+'.npz')
    expected=a.read(name)
    for k in ('n','checks','sha','trajectories'):assert stats[k]==expected[k],k
    assert stats['n']==(1280 if exam else 1024)
    assert stats['checks']==(8*32*10*200*(240+40+24+30+12) if exam else 0)
    bits(s,z['scores'])
    bits(traces[...,:5 if exam else 1,:],z['traces'])
    print(name,'PASS',stats['n'],'lives',stats['checks'],'zero-torque substep checks, p99 max ms',max(np.max(v) for v in stats['p99_ms'].values()))
    np.testing.assert_allclose((r[...,165:,4]*r[...,165:,5]).mean(-1),s[...,1],rtol=1e-13)
    np.testing.assert_allclose(r[...,19].mean(-1),s[...,4],rtol=1e-13)
    if not exam:
        selection(s)
        return
    bits(series,z['series']);bits(b,z['probe'])
    bits(r[...,[3,4,5,7,8,19,21,22,24]].astype('f'),np.load('raw/online.npz')['seconds'])
    lib=np.load('raw/demos_test.npz')['s_other']
    for j in range(32):
        from streams import stitched
        y=a.teacher_seconds(stitched(lib,8101+j,33,False))
        assert np.max(abs(r[:,j,:,:,11:14]-y))<1e-13
    assert np.array_equal(r[2,:,:,:60],r[5,:,:,:60]) and np.array_equal(r[3,:,:,:60],r[6,:,:,:60])
    assert not np.array_equal(r[2],r[7])
    for f in range(5):
        assert np.max(abs(a.teacher_seconds(series[f])-b[2,0,f,98:].reshape(80,4)[:,:3]))<1e-13
    seed=a.tables(r,b,lib,True)
    independent(seed,b,lib)
def dp(d):
    # Distinct implementation: ordered groups, Python integer subset histogram
    vals=sorted((abs(v),int(v>0)) for v in d if v)
    counts={0:1};plus=0;lo=0
    while lo<len(vals):
        hi=lo+1
        while hi<len(vals) and vals[hi][0]==vals[lo][0]:hi+=1
        rank=lo+1+hi
        for _,pos in vals[lo:hi]:
            plus+=rank*pos
            prev=counts.copy()
            for k,num in prev.items():counts[k+rank]=counts.get(k+rank,0)+num
        lo=hi
    minus=max(counts)-plus
    return len(vals),plus/2,minus/2,min(1.,sum(num for k,num in counts.items() if k<=min(plus,minus))*2/(1<<len(vals)))
def independent(seed,b,lib):
    # Independently compute the five registered imitation measures per arena.
    data=b[...,98:].reshape(8,32,5,80,4)
    goal=lib.astype('d').reshape(80,50,3).mean(1)/[.2,.2,.8]
    goal/=np.maximum(1,np.linalg.norm(goal,axis=1)/3)[:,None]
    out=np.empty((8,32,5,5))
    for ix in np.ndindex(8,32,5):
        x=data[ix][:,:3];up=data[ix][:,3]
        err=np.linalg.norm(x-goal,axis=1)
        cos=[];passed=[]
        for j in range(8):
            ss=slice(10*j,10*j+10)
            al=[v@w/(np.linalg.norm(w)*np.linalg.norm(v)) if np.any(v) else 0. for v,w in zip(x[ss],goal[ss]) if np.linalg.norm(w)>.15]
            cos.append(np.mean(al))
            passed.append(up[ss].all() and cos[-1]>=.5 and err[ss].mean()<=.85)
        ind=np.r_[20:40,60:80]
        yaw=np.corrcoef(x[ind,2],goal[ind,2])[0,1] if np.ptp(x[ind,2]) else 0.
        pts=[np.zeros(3)]
        for v,ok in zip(x,up):
            if ok and len(pts)<24 and np.linalg.norm(pts-v,axis=1).min()>.35:pts.append(v)
        V=np.log2(np.linalg.eigvalsh(np.eye(3)+(np.cov(np.array(pts).T,bias=True) if len(pts)>1 else np.zeros((3,3)))/.1225)).sum()/2
        rho=.1*np.dot(.9**np.arange(79,-1,-1),np.exp(-err**2/.245)*up)
        out[ix]=[np.mean(cos),err.mean(),np.mean(passed),yaw,rho*V]
    for j,m in enumerate(a.metrics[:5]):
        assert np.max(abs(seed[m]-out[...,j].mean(-1)))<1e-12
    assert np.max(abs(seed['Hex12_imit_cos']-out[:,:,4,0]))<1e-12
    rows0=rows('paired_holm')
    assert len(rows0)==len({(r['metric'],r['contrast']) for r in rows0})==100
    for row in rows0:
        m=row['metric'];den=a.units.get(m,1)
        z=seed[m]
        if m in a.units:z=np.rint(z*den).astype(int)
        A,B,C,D,R,P,Q,W=z
        diffs=[((C+D)-(A+B))/2,((B+D)-(A+C))/2,((D-C)-(B-A))/2,C-A,D-B,D-C,C-R,C-P,D-Q,C-W]
        d=diffs[a.contrasts.index(row['contrast'])]/den
        assert float(row['mean_delta'])==d.mean()
        assert tuple(float(row[k]) for k in ['nonzero','Wplus','Wminus','p_exact'])==dp(d)
    prev=0.
    for j,row in enumerate(sorted(rows0,key=lambda r:float(r['p_exact']))):
        prev=min(1.,max(prev,float(row['p_exact'])*(100-j)))
        assert prev==float(row['p_holm']) and int(prev<=.05)==int(row['reject'])
    print('PASS independent imitation metrics, 100 exact signed-rank tests, one global Holm family')

def main():
    assert __debug__
    p.check('demos','sources','initial','training','native','frozen','champion','stage2','checksums')
    assert a.audit()['raw_bytes']<30000000 and json.loads(Path('results/audit.json').read_text())==a.audit()
    from generate_demos import generate
    generate(True)
    import gates
    for name in ['pre','champion']:
        old=a.read(name);test=gates.gates(name=='champion')
        for g in [old,test]:g.pop('utc')
        assert old==test and test['passed']
        print(name,'CPU reference, GPU parity and invariants PASS')
    pgpe()
    native(False)
    native(True)
    p.check('checksums')
    print('S2-I0 PASS · 1024 selection + 1280 blind + 5120 clone SHA256 traces')
if __name__=='__main__':main()
