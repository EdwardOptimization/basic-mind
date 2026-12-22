"""Replay frozen native trajectories from source. Does not rerun GPU physics."""
import os,sys
from pathlib import Path
root=Path(__file__).resolve().parent
os.chdir(root)
venv=root.parents[2]/'.venvs/gpu_physics'
if Path(sys.prefix).resolve()!=venv.resolve():
    os.execv(str(venv/'bin/python3'),[str(venv/'bin/python3'),'-B',str(root/'verify.py')])
from replay import replay
from formal import *
from statistics_plan import family,contrasts
from analysis import collect

def independent(x):
    # Signed ranks via pairwise comparisons. Exact distribution via integer generating functions.
    data=[float(z) for z in x if z]
    ranks=[1+sum((abs(t)<abs(v))+(abs(t)<=abs(v)) for t in data) for v in data]
    total=sum(ranks)
    w=sum(a for a,y in zip(ranks,data) if y>0)
    poly=1
    for a in ranks:poly+=poly<<(40*a)
    tails=sum((poly>>(40*i))&((1<<40)-1) for i in range(min(w,total-w)+1))
    return len(data),w/2,min(1.,2*tails/2**len(data))

def validate_stats():
    by=collect(False)
    rows=list(csv.DictReader(open('results/paired_holm.csv')))
    diffs=list(contrasts(by))
    assert len(diffs)==len(rows)==888
    p=[]
    for row,(scope,metric,label,x) in zip(rows,diffs):
        assert (row['scope'],row['metric'],row['contrast'])==(scope,metric,label)
        n,w,prob=independent(x)
        assert (n,w,prob)==(int(row['nonzero']),float(row['Wplus']),float(row['p']))
        assert float(row['delta'])==x.mean() and float(row['median'])==np.median(x)
        p.append(prob)
    order=np.argsort(p)
    adj=np.minimum(1,np.maximum.accumulate(np.arange(len(p),0,-1)*np.array(p)[order]))
    for j,a in zip(order,adj):
        assert float(rows[j]['holm'])==a and int(rows[j]['reject'])==int(a<=.05)
    for row in csv.DictReader(open('results/summary.csv')):
        for k,x in by[row['scope'],row['variant']].items():
            assert float(row[k])==x.mean()
    return len(p),int((adj<=.05).sum())

def main():
    assert __debug__
    permit()
    for stage in ('pre','champion'):
        obj=json.load(open('results/'+stage+'.json'))
        assert obj['passed']
        for d in obj['arms'].values():
            assert d['perm_error']==d['imu_error']==d['v_injection']==d['gpu_v_injection']==0
            assert max(x['action'] for x in d['parity'].values())<1e-5
            assert max(x['full'] for x in d['scaling'])<.01
            if 'uniform_remodel_total' in d:assert np.ptp(d['uniform_remodel_total'])<1e-10
    assert all(v['passed'] and v['active_min']>28 and not v['torque'] for v in json.load(open('results/probe.json')).values())
    panel,audits=replay(75)
    lib=build('independent')
    champions,wins=select(lib,panel,True)
    for x in champions:
        assert x.nbytes==256 and hashlib.sha256(x.tobytes()).hexdigest() in Path('LOCK.md').read_text()
    blind(lib,champions,True)
    files=sorted(Path('raw').glob('blind*.npz'))+sorted(Path('raw').glob('selection*.npz'))
    assert len(files)==98
    worst=(0,'',0);checks=0;lives=0
    for path in files:
        with np.load(path) as raw:
            c=raw['checks'];i=int(c[:,4].argmax())
            worst=max(worst,(float(c[i,4]),path.name,int(raw['seeds'][i])))
            checks+=int(c[:,2].sum());lives+=len(c)
            assert not c[:,0].any()
    assert lives==3904 and checks==18432000
    count,hits=validate_stats()
    out=dict(PASS=True,PGPE=75,worlds=int(audits[:,:,0].sum()),max_constraints=int(audits[:,:,2].max()),
        overflows=int(audits[:,:,3].sum()),iteration_limits=int(audits[:,:,6].sum()),
        native_lives=lives,selection=1024,blind=2880,clones=2880,hashes=1024+2880*3,
        broken_joint_substeps=checks,torque=0,worst_life_p99_us=worst,holm_tests=count,rejected=hits)
    if Path('results/verification.json').exists():
        assert json.loads(Path('results/verification.json').read_text())==json.loads(json.dumps(out))
    print(json.dumps(out,indent=2))
    if Path('checksums.sha256').exists():check('checksums')
    return out
if __name__=='__main__':
    data=main()
    if not Path('results/verification.json').exists():
        Path('results/verification.json').write_text(json.dumps(data,indent=2)+'\n')
