from run_l1b import *
from living_mind import P,SHA
import multiprocessing as mp, mujoco as mj, csv
from quad_env import xml
from scipy import stats
from itertools import product
lock=json.load(open('frozen.json'))
def audit(pair):
    arm,s=pair
    raw=np.load(f'raw/{arm}_{s}.npz')
    a=raw['trace']
    assert a.shape==(13500,26) and np.isfinite(a).all()
    alt=run(arm,s,lock['configs'].get(arm,{}),counter=True)
    assert np.delete(a,4,1).tobytes()==np.delete(alt['trace'],4,1).tobytes(),pair
    for k in set(raw.files)-{'trace'}:assert np.array_equal(raw[k],alt[k])
    if arm in ARMS[:2]:
        assert raw['hash3000']==raw['hash12000'] and not a[3000:12000,10].any()
        assert np.array_equal(raw['3000'],raw['12000'])
    assert not a[a[:,9]==0,8].any()
    m=mj.MjModel.from_xml_string(xml())
    d=mj.MjData(m)
    mj.mj_forward(m,d)
    assert d.ncon==0
    prev=np.zeros(8)
    maxerr=0.
    for i,row in enumerate(a):
        if i==3000:m.actuator_gear[:2,0]=[-.5,.05];m.dof_damping[7]=5.4
        if i==12000:m.actuator_gear[:2,0]=1.;m.dof_damping[7]=.36
        d.ctrl[:]=prev*.68
        if 3000<=i<12000:d.ctrl[0]+=.2
        d.xfrc_applied[1,:3]=row[23:]
        pen=0.
        for j in range(4):
            mj.mj_step(m,d)
            if d.ncon:pen=max(pen,-d.contact.dist.min())
        maxerr=max(maxerr,abs(pen*1000-row[3]),abs(d.qpos[0]-row[11]),abs(d.qpos[1]-row[12]))
        prev=row[15:23].astype('f')
    return dict(arm=arm,seed=s,replay_error=float(maxerr),peak=float(a[:,3].max()),p99=float(np.percentile(a[:,4],99)),counter_error=0.)
def statistics():
    rows=list(csv.DictReader(open('results/contrasts.csv')))
    ps=[]
    assert len(rows)==12
    for r,(arm,k) in zip(rows,lock['tests']):
        assert (r['rival'],r['metric'])==(arm,k)
        def metric(name,s):
            z=np.load(f'raw/{name}_{s}.npz')
            if k=='post':return z['12000'][:,0].mean()
            b=z['trace'][dict(healthy=slice(1500),noise=slice(1500,3000),late=slice(9000,12000),immediate=slice(12000,12250))[k.split('_')[0]]]
            return b[:,1].sum() if k.endswith('caps') else b[:,0].mean()
        x=np.array([metric(ARMS[0],s)-metric(arm,s) for s in range(101,111)])
        y=x[x!=0]
        ranks=stats.rankdata(abs(y))
        sums=[0]
        for v in ranks:sums+=[i+v for i in sums]
        obs=min(ranks[y>0].sum(),ranks[y<0].sum())
        w=min(1,2*sum(i<=obs for i in sums)/len(sums))
        se=x.std(ddof=1)/np.sqrt(10)
        p=2*stats.t.sf(abs(x.mean())/se,9) if se else float(x.mean()==0)
        ci=stats.t.isf(.025,9)*se
        assert np.allclose([float(r[z]) for z in ['effect','low','high','t','w']],[x.mean(),x.mean()-ci,x.mean()+ci,p,w],atol=1e-11,rtol=1e-10)
        ps.append([p,w])
    for j,key in enumerate(['t_holm','w_holm']):
        last=0
        for n,i in enumerate(sorted(range(12),key=lambda i:ps[i][j])):
            last=min(1,max(last,(12-n)*ps[i][j]))
            assert abs(last-float(rows[i][key]))<1e-10
    for row in rows:assert (row['pass']=='True')==(max(float(row[k]) for k in ['t_holm','w_holm'])<.05)
if __name__=='__main__':
    assert mj.__version__=='4.0.0' and sha(P)==SHA
    assert all(sha(p)==h for p,h in lock['hashes'].items())
    assert len(list(Path('raw').glob('*.npz')))==50
    for line in Path('checksums.sha256').read_text().splitlines():
        h,p=line.split('  ',1)
        assert sha(p)==h,p
    birth=[Path(p).read_text() for p in ('train_base.py','warm.py','gate.py')]
    assert all('qfrc_'+'actuator' not in Path(p).read_text() for p in lock['hashes'] if p.endswith('.py'))
    assert 'q.step(u[i])' in birth[0] and 'q.step(a.numpy())' in birth[1] and 'q.step(a.numpy())' in birth[2]
    curve=list(csv.DictReader(open('results/train_curve.csv')))
    assert len(curve)==1160 and max(int(r['reserved_bytes']) for r in curve)<=2.5*1024**3
    statistics()
    with mp.get_context('fork').Pool(8) as pool:
        records=pool.map(audit,[(a,s) for a in ARMS for s in range(101,111)],chunksize=1)
    ok=all(r['replay_error']==0 and r['peak']<26 and r['p99']<1 for r in records)
    result=dict(passed=ok,runs=records,genome_sha=sha(P),locked_hashes=True,statistics=True,sleep_updates=0,split_gradients=0,initial_penetration=0,birth_check='source and training assertions',backward_check='black-box NumPy boundary')
    json.dump(result,open('results/audit.json','w'),indent=2)
    print(ok,max(r['replay_error'] for r in records),max(r['peak'] for r in records),max(r['p99'] for r in records))
    assert ok
