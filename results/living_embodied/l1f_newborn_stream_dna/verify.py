"""Audit failure -> 1. Reproduced development stop -> 2. No formal entry point."""
import os,sys,hashlib,subprocess,math,csv,json,tempfile,re,inspect,itertools
from pathlib import Path
assert __debug__
os.chdir(Path(__file__).resolve().parent)
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
Path('.cache').mkdir(exist_ok=True)
os.environ['TMPDIR']=str(Path('.cache').resolve())
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def check_manifest():
    lines=Path('checksums.sha256').read_text().splitlines()
    paths={str(p) for p in Path('.').rglob('*') if p.is_file() and p.parts[0] not in ('.cache','__pycache__','checksums.sha256')}
    listed=set()
    for line in lines:
        val,p=line.split('  ',1);p=str(Path(p))
        assert p in paths and p not in listed and digest(p)==val,p
        listed.add(p)
    assert paths==listed,paths^listed
    assert digest('quad_env.py')=='ea45d91422cefb2437b71c59b9cf798cb4af82e05b5148f98ff9ae8f7321d13a'
    print('SHA-256 OK',len(paths),'files',flush=True)
if __name__=='__main__':check_manifest()
import numpy as np,multiprocessing as mp
from scipy.special import stdtr
from lives import arguments,ARMS,DEV,path,genome
from rig import TRAIN
from interface import Motor,lib
from train import evaluate
from bounds import instrument,measured
from diagnostics import stress,upright
def read(name):return list(csv.DictReader(open('results/'+name+'.csv')))
def load(name):return json.load(open('results/'+name+'.json'))
def close(a,b):assert math.isclose(float(a),float(b),abs_tol=1e-10,rel_tol=1e-10),(a,b)
def code_audit():
    src='\n'.join(Path(k).read_text() for k in ['brain.cpp','interface.py','lives.py','rig.py','train.py','quad_env.py'])
    assert not re.search(r'backward|autograd|replay|\.grad\b|\bsvd\b|ppo|\bpca\b|\.pt\b|torch\.load|\.backprop|import pickle|\.\./|wiki/',src,re.I)
    core=Path('brain.cpp').read_text()+Path('interface.py').read_text()
    assert not re.search('flipp|injur|stage|dead|gear|torque|qfrc|load\\(|torch|force|fstream|fopen|random_device',core,re.I)
    assert 'w[M]{}' in core and 'if(learn)' in core and 'void tick(Brain*b,const float*o,double v,const double*x,int learn' in core
    assert 'torch' not in sys.modules and list(inspect.signature(Motor.act).parameters)==['self','o','v']
    assert DEV==(101,102,103,104) and TRAIN==tuple(range(1,17)) and not set(DEV)&set(TRAIN)
    assert not Path('raw/stream_dna.npz').exists()
    assert set(p.stem for p in Path('raw').glob('m*.npz'))=={Path(path(*arg)).name for arg in arguments(range(3))}
    assert Path('raw/training.log').read_text().count('GPU NVIDIA GeForce RTX 5080')==3
    rng=np.random.default_rng(77);n=0;peak=0.
    for m in range(3):
        a=np.load('raw/evo%d_archive.npz'%m)
        for g in [*a['genomes'],genome(m,ARMS[2])]:
            assert g.nbytes==160<1024 and np.isfinite(g).all()
            b=Motor(g,m,101)
            def f(x):
                out=np.empty(4);lib.check(b.b,x.ctypes.data,out.ctypes.data);return out
            for x in rng.normal(size=(32,6)):
                y=f(x)
                neg=x.copy();neg[:4]*=-1
                peak=max(peak,max(abs(f(neg)+y)))
                z=x.copy();z[:4]=0
                assert f(z)[3]==0
                z=x.copy();z[5]=0
                assert f(z)[3]==0
                n+=1
    assert peak<1e-6
    print('Local update OK',n,'odd/zero tests, max residual',peak,flush=True)

def curve_audit(pool):
    curves=read('evolution')
    assert len(curves)==39
    for m in range(3):
        a=np.load('raw/evo%d_archive.npz'%m);t,v=a['training'],a['validation']
        assert t.shape==(13,24,6,4) and v.shape==(13,10,4)
        assert a['genomes'].shape==(300,40)
        idx=0
        for j in range(13):
            r=curves[13*m+j]
            fit=t[j,:, :,0].astype(float).mean(1)
            for field,value in zip(r,[m,j,fit.mean(),fit.max(),v[j,:,0].astype(float).mean(),v[j,:,1].astype(float).mean()]):close(r[field],value)
            size=23 if j else 24
            np.testing.assert_allclose(fit[:size],a['fitness'][idx:idx+size],atol=5e-5)
            idx+=size
            assert any((g==a['champions'][j]).all() for g in a['genomes'][:idx][np.isclose(a['fitness'][:idx],fit.max(),atol=5e-5)])
        # Every champion, both ranking and validation panels.
        jobs=[(g,m,s,1000 if s<=6 else 1750) for g in a['champions'] for s in TRAIN]
        expected=np.array(pool.map(evaluate,jobs,chunksize=1),dtype='f').reshape(13,16,4)
        assert np.array_equal(expected[:,6:],v)
        assert all(any(np.array_equal(row,expected[j,:6]) for row in t[j]) for j in range(13))
    print('39 generations of champions replayed on 16 training worlds',flush=True)

def gates():
    doc=load('pregate');rows=read('summary')
    assert doc['formal_n']==0 and doc['dev_seeds']==list(DEV) and doc['status']=='STOP_PRE_GATE'
    assert len(rows)==36 and len(doc['attempts'])==3
    raw={}
    for r,arg in zip(rows,arguments(range(3))):
        m,arm,s=arg
        assert (int(r['mode']),r['arm'],int(r['seed']))==arg and r==read('dev%d'%m)[ARMS.index(arm)*4+s-101]
        f=np.load(path(*arg)+'.npz');x=f['metrics'];lat=f['latency_ns']
        assert np.min(lat)>0
        measures={}
        for key,start,stop in [('early',0,30),('late',240,300),('s1',0,300),('f1',300,390),('f2',390,480),('inj_early',480,510),('inj_late',660,720)]:
            y=x[start*50:stop*50]
            for k,val in zip(['mm_s','caps','upright','sigma','tau_steps','w_norm','max_up'],[y[:,0].mean(),y[:,1].sum(),(y[:,2]>.7).mean(),y[:,3].mean(),y[:,4].mean(),y[:,6].mean(),y[:,2].max()]):
                measures[key+'_'+k]=val
        for j,t in enumerate([15000,19500],1):
            lasts=[sum(1 for z in seq) for ok,seq in itertools.groupby(x[t:t+4500,2]>.7) if ok]
            measures['flip%d'%j]=int(max(lasts,default=0)>=50)
            assert not measures['flip%d'%j] and r['t%d_s'%j]==r['recovery%d_mm_s'%j]==''
        measures.update(anneal=measures['late_sigma']/measures['early_sigma'],leg_ground_substeps=0,p99_ms=np.quantile(lat,.99)/1e6)
        for k,val in measures.items():close(r[k],val)
        raw[arg]=measures
    def sample(m,arm,k):return np.array([raw[m,arm,s][k] for s in DEV],float)
    for m,g in enumerate(doc['attempts']):
        a,b,c=ARMS
        def avg(arm,key):return sample(m,arm,key).mean()
        for arm in ARMS:
            for k,v in g['arms'][arm].items():close(v,avg(arm,k))
        speed=avg(a,'late_mm_s');gap=speed-avg(b,'late_mm_s')
        data=np.load('raw/evo%d_archive.npz'%m)
        gain=np.diff(data['validation'][[0,-1],:,1].astype(float).mean(1))[0]
        close(gap,g['delta_babble']);close(gain,g['validation_gain'])
        assert hashlib.sha256(data['champions'][-1].tobytes()).hexdigest()==g['candidate_f32_sha256']
        outcomes=[speed>=40 and avg(a,'s1_caps')>=3 and gap>=20,avg(a,'flip1')>=.5 and avg(a,'flip1')>avg(b,'flip1'),
                  gain>=5 and all(avg(a,k)>avg(c,k) for k in ('late_mm_s','s1_caps','flip1'))]
        assert outcomes==[g[k] for k in 'ABC']==[False]*3
        print('M%d'%m,round(speed,4),round(gap,4),'mm/s', 'A/B/C FAIL')
    contrasts=read('contrasts');assert len(contrasts)==21
    tests=[]
    for row in contrasts:
        m=int(row['mode']);d=sample(m,ARMS[0],row['metric'])-sample(m,row['vs'],row['other_metric'])
        close(d.mean(),row['difference'])
        pt=2*stdtr(3,-abs(2*d.mean()/d.std(ddof=1))) if d.any() else 1.
        z=d[d!=0];p=abs(z)
        ranks=np.array([1+(p<u).sum()+((p==u).sum()-1)/2 for u in p])
        w=abs(np.sign(z)@ranks)
        vals=[abs(sum(r if i>>j&1 else -r for j,r in enumerate(ranks))) for i in range(2**len(z))]
        pw=np.mean(np.array(vals)>=w)
        close(pt,row['p_t']);close(pw,row['p_w']);tests.append((pt,pw))
    for p,k in zip(np.array(tests).T,['p_t_holm','p_w_holm']):
        idx=np.argsort(p)
        adjusted=np.minimum(1,np.maximum.accumulate(p[idx]*np.arange(len(p),0,-1)))
        for j,value in zip(idx,adjusted):close(contrasts[j][k],value)
    assert all(float(r['p_w_holm'])>=.05 and int(r['dual'])==0 for r in contrasts)
    print('21 dev-only paired contrasts, two Holm families OK',flush=True)

def audited(pool):
    results=pool.map(measured,arguments(range(3)),chunksize=1)
    checks,bounds=zip(*results)
    assert max(bounds)<3 and list(checks)==load('replays')
    audit=load('audit')
    assert audit['max_life_p99_ms']==max(c['p99_ms'] for c in checks)<.5
    assert audit['flip_phase_min_gap_m']==min(r['min_gap_m'] for r in checks)>0
    assert audit['max_up']==max(r['peak_up'] for r in checks)
    assert audit['dev_lives']==len(checks)==36 and audit['substeps']==36*36000*4
    assert audit['dead_shadow_substeps']==sum(c['shadow_steps'] for c in checks)==1728000
    assert not any(audit[k] for k in 'formal_lives initial_deterministic_norm ppo pca backward autograd_grad peak_dead_torque bit_differences max_initial_ncon flip_leg_contacts'.split())
    assert 'torch' not in sys.modules
    print('All 36 lives OK, max |w|+|dw|',max(bounds),'no clipping. Torque & command counterfactuals OK',flush=True)
    for jobs,func,name in [([(s,a,t) for a in (.5,1.5,8) for t in (.2,2,5,15,40) for s in TRAIN[:8]],stress,'gap'),(arguments([1]),upright,'upright_injury')]:
        rec=read(name);assert len(rec)==len(jobs)
        for row,ref in zip(pool.map(func,jobs,chunksize=1),rec):
            for k,v in row.items():
                if k=='arm':assert v==ref[k]
                else:close(v,ref[k])
    print('120 physical probes and 12 separate injury diagnostics OK',flush=True)

if __name__=='__main__':
    code_audit();gates()
    with tempfile.TemporaryDirectory(dir='.cache') as tmp:
        compiled=Path(tmp)/'brain.so'
        subprocess.run(['g++','-std=c++17','-O3','-ffp-contract=off','-fPIC','-shared','brain.cpp','-o',str(compiled)],check=True)
        assert digest('brain.so')==digest(compiled)
        instrument(tmp)
        with mp.get_context('fork').Pool(12) as pool:
            curve_audit(pool)
        with mp.get_context('fork').Pool(12) as pool:
            audited(pool)
    print('AUDIT PASS | SCIENCE STOP_PRE_GATE | formal n=0')
    sys.exit(2)
