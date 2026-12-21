"""Read-only verification. Rebuild the statistics from raw rows and replay B in memory."""
import csv,ctypes as ct,gzip,hashlib,json,math,os,sys
from pathlib import Path
root=Path(__file__).resolve().parent
os.chdir(root)
if not __debug__:raise RuntimeError('Assertions required')
os.environ.update(HOME=str(root/'home'),TMPDIR=str(root/'tmp'),XDG_CACHE_HOME=str(root/'cache'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='24')
import numpy as np
from scipy import stats
D=Path('results')
def load(f):
    with open(D/f) as fp:return list(csv.DictReader(fp))
def check(cond,label):
    if not cond:raise AssertionError(label)
def eq(a,b):
    if not math.isclose(float(a),float(b),rel_tol=2e-10,abs_tol=1e-10):raise AssertionError((a,b))
def hashfile(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def manifest(f):
    for line in Path(f).read_text().splitlines():
        digest,p=line.split('  ',1)
        assert digest==hashfile(p),p
        if '/raw/' in p:assert digest==hashfile('raw/'+Path(p).name)
manifest('lock.sha256');manifest('inputs.sha256')
assert '5651ac78a4c186762164b0918472758b2788e843180372c81dcd09f463a0f798'==hashfile('LOCK.md')
if Path('checksums.sha256').is_file():manifest('checksums.sha256')
panel=np.fromfile('raw/panel.bin','<f4').reshape(32,52)
assert len(set(map(bytes,panel)))==32
for j,p in [(0,'warp_aligned'),(16,'500k')]:
    assert panel[j].tobytes()==np.load(f'raw/evo_dna_{p}.npz')['dna'].tobytes()
rows=load('candidates.csv')
assert len(rows)==32
for i,r in enumerate(rows):
    assert i==int(r['id']) and r['sha256']==hashlib.sha256(panel[i].tobytes()).hexdigest()
s=json.loads((D/'summary.json').read_text()); audit=json.loads((D/'audit.json').read_text())
build=load('build.csv')
assert len(build)==64
for r in build:
    ref='E1c' if r['variant'] in ('E1c','contract','fastvec','fastall') else 'E3'
    assert int(r['bitdiff_'+ref])==0 and float(r['maxdiff_'+ref])==0
    assert int(r['first_action_diff_tick_vs_E3'])==(0 if ref=='E1c' else -1)
for k,u in s['build'].items():
    sel=[r for r in build if r['variant']==k]
    assert {int(r['seed']) for r in sel}==set(range(101,109))
    for field in ['healthy','storm']:eq(u[field],np.mean([float(r[field]) for r in sel]))
names=['E1c','E3']; groups={'history':range(101,109),'main':range(1101,1125),'left':range(1101,1109)}
lives=[(d,g,str(seed)) for g in groups for d in names for seed in groups[g]]
expected=[(*life,b) for life in lives for b in (['pre',*'PNLRZ']+(['K','A_anneal'] if life[1]!='left' else []))]
with np.load(D/'ticks.npz') as t:
    raw=t['raw'];comparisons=t['R']
    assert list(map(tuple,t['id']))==expected
assert raw.shape==(608,1500,4) and np.isfinite(raw).all() and not raw[:,:,2].any()
assert comparisons.shape==(80,1500,2) and not comparisons.any()
assert (audit['R_ticks'],audit['rank_lives'],audit['fork_windows'],audit['lives'])==(120000,2048,608,80)
cl=load('clone.csv')
assert [(r['dna'],r['group'],r['seed']) for r in cl]==lives
for k,v in audit['maxima'].items():
    eq(v,max(abs(float(r[k])) for r in cl))
    assert (0<=v<1e-6 if k=='time_diff' else v==0)
fr=load('forks.csv')
assert [(r['dna'],r['group'],r['seed'],r['branch']) for r in fr]==expected
data={k:r for k,r in zip(expected,fr)}
for a,r in zip(raw,fr):
    assert float(r['torque'])==0
    eq(a[:,0].mean(),r['v']);eq(a[:,1].sum(),r['caps']);eq(a[:,3].min(),r['min_up'])
    if r['branch'] in ('P','Z','N','K','A_anneal'):assert float(r['dw'])==0
    if r['branch'] in ('P','Z','A_anneal'):assert float(r['ou_norm'])==0
with gzip.open(D/'windows.csv.gz','rt') as f:
    win=csv.DictReader(f)
    for a,k in zip(raw,expected):
        for length in (1,5):
            for i,x in enumerate(a.reshape(-1,length*50,4)):
                r=next(win)
                assert tuple(r[z] for z in ['dna','group','seed','branch'])==k
                assert int(r['seconds'])==length and int(r['start_s'])==(240 if k[3]=='pre' else 270)+i*length
                eq(x[:,0].mean(),r['v']);eq(x[:,1].sum(),r['caps']);eq(x[:,3].min(),r['min_up'])
                assert float(r['torque'])==0
                if k[3]=='K' and int(r['start_s'])!=275:assert float(r['ou_norm'])==0
    assert next(win,None) is None
def values(d,g,b,col='v'):
    return np.array([float(data[d,g,str(i),b][col]) for i in groups[g]])
for d in names:
    for g in groups:
        u=s['fork'][d][g]
        ids=np.array(groups[g])
        low=(values(d,g,'P','life_min_up')>0)&(values(d,g,'pre')>=30)&(values(d,g,'P')<10)
        assert ids[low].tolist()==u['pits']
        for b in u['means']:
            eq(u['means'][b]['v'],values(d,g,b).mean())
            if b in u['rescues']:eq(u['rescues'][b],sum(low&(values(d,g,b)>=40)&(values(d,g,b,'caps')>0)))
        if g=='main':assert u['confirmed']==bool(low.sum()>=4 and 3*u['rescues']['N']>=2*low.sum())
    tests=s['fork'][d]['pairs']
    assert set(tests)==set('N-P L-N R-L P-Z K-P A_anneal-P'.split())
    for key,r in tests.items():
        u,v=key.split('-')
        x=values(d,'main',u)-values(d,'main',v)
        n=len(x);mean=math.fsum(x)/n;se=math.sqrt(math.fsum((x-mean)**2)/(n*(n-1)))
        h=stats.t.isf(.025,n-1)*se
        # Exact null distribution of the signed-rank statistic, independent of scipy.wilcoxon.
        assert len(set(abs(x)))==24 and all(x!=0)
        pos=sum(i+1 for i,j in enumerate(np.argsort(abs(x))) if x[j]>0)
        W=min(pos,n*(n+1)//2-pos)
        ways=[1]+[0]*W
        for k in range(1,n+1):
            for j in range(W,k-1,-1):ways[j]+=ways[j-k]
        for k,val in dict(n=n,mean=mean,median=np.median(x),lo=mean-h,hi=mean+h,t=mean/se,pt=2*stats.t.sf(abs(mean/se),n-1),W=W,pw=min(1,2*sum(ways)/2**n),positive=sum(x>0)).items():
            eq(r[k],val)
for r in load('pairs.csv'):
    for k,v in s['fork'][r['dna']]['pairs'][r['contrast']].items():eq(r[k],v)
rankrows=load('ranks.csv');assert len(rankrows)==256
rank={(r['body'],r['mode'],int(r['id'])):r for r in rankrows}
ok={'WarpLong':True,'WarpShort':True}
def allowed(row):
    return all(float(row[k])==0 for k in ('healthy_awake','healthy_diff','storm_awake','all_silent_diff','fall','torque','nonfinite')) and (n=='6' or float(row['return_ms'])<=200)
for n in ('8','6'):
    for mode in ['CPULong','CPUShort','WarpLong','WarpShort']:
        rawC=load(mode+n+'.csv')
        assert [(int(r['id']),int(r['seed'])) for r in rawC]==[(i,j) for i in range(32) for j in range(1,9)]
        for i,r in enumerate(rawC):
            assert all(math.isfinite(float(v)) for v in r.values())
            assert int(r['mask'])==(10 if n=='8' else [10,2,40,32,10,8,40,32][i%8])
            assert float(r['torque'])==float(r['nonfinite'])==0 and float(r['clock_error'])<(.5 if mode.startswith('Warp') else 1e-6)
        vals={'pure_mean':[],'S':[]}
        for i in range(32):
            rows=rawC[8*i:8*i+8]
            def adjust(k):return [float(r[k]) if float(r['fall'])==0 else 0. for r in rows]
            a=sorted(adjust('pure_v'));avg=sum(a)/8
            vals['pure_mean'].append(avg)
            vals['S'].append(.4*avg+.2*(a[3]+a[4])+.2*(.25*a[1]+.75*a[2])+sum(adjust('pure_caps'))/4+sum(adjust('captures'))/32)
        if mode=='CPULong':gold=vals;ref=rawC
        item=s['rank'][n][mode]
        safe=sum(map(allowed,rawC));fp=sum(allowed(u) and not allowed(v) for u,v in zip(rawC,ref))
        missed=sum(allowed(u) and float(v['fall'])>0 for u,v in zip(rawC,ref))
        for k,v in dict(safe=safe,false_safe=fp,missed_fall=missed,conditional=fp/safe,unconditional=fp/256).items():eq(item['safety'][k],v)
        for k,x in vals.items():
            y=gold[k];res=item[k]
            order=lambda z:sorted(range(32),key=lambda i:-z[i])
            a,b=order(x),order(y)
            for i in range(32):
                eq(rank[n,mode,i][k],x[i]);eq(rank[n,mode,i]['rank_'+k],a.index(i)+1)
            rho=np.corrcoef(stats.rankdata(x),stats.rankdata(y))[0,1]
            hit=len(set(a[:8])&set(b[:8]));h3=len(set(a[:3])&set(b[:3]))
            for field,z in dict(rho=rho,tau=stats.kendalltau(x,y).statistic,r=np.corrcoef(x,y)[0,1],hit8=hit,hit3=h3,recall8=hit/8,recall3=h3/3).items():eq(res[field],z)
            assert res['passed']==bool(rho>=.60 and hit>=5)
            if mode in ok:ok[mode]&=res['passed']
assert ok==s['passes']==audit['warp_pass'] and audit['rank_torque']==0
log=Path('warp.log').read_text()
assert log.count('saved')==audit['gpu_saved']==4
for k in ['solver','linesearch']:assert log.count(k+' iterations limit reached')==audit[k]
print('PASS | hashes, build contrasts, 608 windows, 12 paired tests, 2048 ranking lives, safety and ranks',flush=True)
def ptr(x):
    assert x.flags.c_contiguous
    return ct.c_void_p(x.ctypes.data)
def replay():
    # Recreate long streams independently. Never import the generation/analysis modules.
    lib=ct.CDLL('./fork.so');native=ct.CDLL('./native8.so')
    assert lib.init()==native.init()==0
    for g,seq in groups.items():
        seeds=list(seq)*2;n=len(seeds);mask=8 if g=='left' else 10
        wx=np.empty((n,16500,41));noise=np.empty((n,16500,8,18),'f');goals=np.empty((n,2048,2))
        for i,j in enumerate(seeds):
            gen=np.random.default_rng(20000+j)
            wx[i,:,:38]=gen.normal(size=(16500,38))*.0005
            wx[i,:,38:]=gen.normal(size=(16500,3))*.2
            wx[i,1500:3000]*=10
            noise[i]=np.random.default_rng(50000+j).standard_normal((16500,8,18),dtype='f')
            a,l=np.random.default_rng(j).uniform([-np.pi,.6],[np.pi,1],(2048,2)).T
            goals[i,:,0]=l*np.cos(a);goals[i,:,1]=l*np.sin(a)
        genes=np.repeat(panel[[0,16]],len(seq),axis=0).astype('d');masks=np.full(n,mask,'i')
        windows=np.empty((n,8,1500,160));ini=np.empty((n,8,144));q=np.zeros((n,12));pair=np.empty((n,1500,2))
        lib.audit(n,*map(ptr,[genes,wx,goals,noise,masks,windows,ini,q,pair]))
        assert not pair.any() and not np.delete(q,9,axis=1).any() and q[:,9].max()<1e-6
        # Original uninstrumented native.batch, 15000 ticks ending at pure-window boundary.
        cfg=np.ones((len(seq),3));cfg[:,0]=mask
        w=wx[:len(seq),:15000].copy();z=noise[:len(seq),:15000].copy()
        dna=panel[[0,16]].astype('d')
        out=np.empty((n,22));trace=np.empty((n,15000,32))
        native.batch(2,len(seq),15000,13500,15000,*map(ptr,[w,goals,z,cfg,dna]),0,ptr(out),ptr(trace))
        assert not out[:,11].any()
        for j,seed in enumerate(seeds):
            for m,b in enumerate(['pre',*'PNLRZ']+([] if g=='left' else ['K','A_anneal'])):
                k=expected.index((names[j//len(seq)],g,str(seed),b))
                orig=windows[j,m]
                assert np.array_equal(orig[:,[0,4,12,13]],raw[k])
                if m<2:
                    t=trace[j,12000+1500*m:13500+1500*m]
                    assert np.array_equal(t[:,0]*1000,orig[:,0]) and np.array_equal(t[:,1],orig[:,4])
                if b=='Z':assert not ini[j,m].any()
                elif b not in ['pre','A_anneal']:assert np.array_equal(ini[j,m],ini[j,1])
        print('PASS | replay',g,n,'full R comparisons and original P',flush=True)
replay()
print('PASS | evidence verified. Warp release:',ok)
