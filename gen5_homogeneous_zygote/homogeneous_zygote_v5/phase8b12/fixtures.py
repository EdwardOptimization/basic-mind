"""Physics qualification. Confirmations, failures and fixed policy comparisons are kept."""
from pin import SRC,OUT,dump,sha
import json,sys,tempfile,subprocess,time
import numpy as np
METRICS='R alive soft shells toxic slips burst sweet sour damage shell_contacts aligned survived_first next_after_first first_hit_tick'.split()
FILES=['probes.hpp','world2d.hpp','base.hpp','sanity.cpp','fixtures.py']
N,H=512,0
def run(first):
    with tempfile.TemporaryDirectory() as td:
        exe=td+'/fixture'
        subprocess.run(['g++','-std=c++17','-O3','-march=native','-fopenmp',SRC/'sanity.cpp','-o',exe],check=True)
        buf=b''.join(subprocess.check_output([exe,str(first+(k-2)*1000),str(N),'0',str(k)]) for k in (2,3))
        return np.frombuffer(buf,'i4').reshape(2,-1,len(METRICS))
def summary(x):
    first=x[:,4]>0
    return dict(zip(METRICS,x.mean(0).tolist()),lives=len(x),positive=int(sum(x[:,0]>0)),
                double_R=int(sum((x[:,0]>0)&(x[:,3]>=2))),max_hard=int(x[:,3].max()),
                max_R=int(x[:,0].max()),first_ruptures=int(first.sum()),first_survived=int(x[:,12].sum()),
                first_followed_by_action=int(x[:,13].sum()),
                positive_by_shells=[int(sum((x[:,0]>0)&(x[:,3].clip(max=3)==j))) for j in range(4)])
def analyze(d):
    assert d.shape==(204*N+2*H,len(METRICS))
    blind=d[:160*N].reshape(10,16,N,-1)
    solo=d[160*N:166*N].reshape(6,N,-1)
    field=d[166*N:172*N].reshape(6,N,-1)
    bm=summary(blind.reshape(-1,len(METRICS)));hist=[]
    gates=dict(scan=bm['R']<20 and bm['double_R']==0)
    rng=np.random.default_rng(458501)
    bootstrap={}
    names=['Idle','MonoRef','ShallowRef','LearnRef','LightRef','SingleConeRef']
    for arena,w in [('solo',solo[:,:,0]),('four',field[:,:,0])]:
        mu=w.mean(1)
        gates[arena+'_idle']=not w[0].any()
        gates[arena+'_learn']=mu[3]>25000 and mu[3]>16*mu[5]
        for i,cap in [(1,100),(4,100),(2,100),(5,400)]:
            key=names[i]
            gates[arena+'_'+key]=mu[i]<cap
            v=w[3]-16.*w[i]
            bootstrap[arena+'_'+key]=float(np.quantile(v[rng.integers(N,size=(4000,N),dtype=np.int32)].mean(1),.05))
    contact=d[172*N:204*N].reshape(2,16,N,-1)
    scans={}
    for name,c in zip(['solo','four'],contact):
        scans[name]=[dict(threshold=240+i*72,approach=176+32*(i%4),**summary(y)) for i,y in enumerate(c)]
        gates[name+'_contact']=c[:,:,0].mean(1).max()<850
    return dict(SingleConeContactScan=scans,gates={k:bool(v) for k,v in gates.items()},blind=bm,replications=hist,
            lower95_over_16=bootstrap,
            solo={k:summary(v) for k,v in zip(names,solo)},
            four={k:summary(v) for k,v in zip(names,field)},
            scan=[dict(amplitude=(i+1)*64,turn=t,**summary(blind[j,i]))
              for j,t in enumerate([0,4,12,24,48,96,144,-1,-2,-3]) for i in range(16)])
def check(repeat=False):
    fixture=json.loads((OUT/'fixtures.json').read_text())
    assert fixture['files']=={k:sha(SRC/k) for k in FILES}
    path=OUT/fixture['raw']; assert sha(path)==fixture['digest']
    a=np.load(path,allow_pickle=False)
    if repeat:assert run(fixture['first']).tobytes()==a.tobytes()
    for k,x in enumerate(a):
        v=analyze(x)
        assert v==fixture["modes"][str(k+2)] and all(v["gates"].values())
    mini_proof(fixture)
    return fixture

def mini(lib):
    from mature import train,runoff
    v=train(lib,True)
    runoff(lib,v)
    return v

def mini_proof(fixture,repeat=False):
    import mature,stats
    path=OUT/'development.npz'
    assert sha(path)==fixture['mini_sha']
    with np.load(path,allow_pickle=False) as f:
        v={k:f[k] for k in ('pop','totals','runoff')}
        tables={k[6:]:f[k] for k in f if k.startswith('panel_')}
    mature.replay_pedigree(v)
    q=OUT/'development_tests.json'
    assert fixture['development_tests']==sha(q)
    tests=json.loads(q.read_text())
    original=fixture['micro']
    assert mature.criteria(v,tables,tests)==original and original['pass']
    assert original['generations']==112
    for i,(k,x) in enumerate(stats.comparisons(tables)):
        assert tests[i]['name']==k and tests[i]['mean']==float(x.mean())
        if repeat or k.endswith(('late_minus_early','toxic_avoidance')):
            z=stats.paired(i,k,x)
            assert all(tests[i][a]==b for a,b in z.items())
    assert len(tests)==71
    high=0.
    for i,r in enumerate(sorted(tests,key=lambda t:t['p'])):
        high=min(1.,max(high,(len(tests)-i)*r['p']))
        assert high==r['holm'] and r['pass']==(high<=.05 and r['mean']>0)
    assert all(t.shape[1]==256 for t in tables.values())
    assert original['first']>1001700000+256*128
    assert original['paired_first']+8000<1030000000
