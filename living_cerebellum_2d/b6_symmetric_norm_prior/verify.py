import os
from pathlib import Path
os.environ.update(TMPDIR=str(Path.cwd()),CUDA_CACHE_PATH=str(Path.cwd()/'.cuda'),MPLCONFIGDIR=str(Path.cwd()/'.mpl'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1')
from audit import run,sha,t as torch,check_mode,read
from report import *
from scipy.stats import ttest_rel,mannwhitneyu
from PIL import Image
def matches(x,y):np.testing.assert_allclose(x,y,atol=2e-11,rtol=2e-10)
def independent(d):
    # Separate estimators and indexing from the publication code.
    by=d['by_size'].set_index(['task','arm','size','seed','model','group','metric'])
    assert by.index.is_unique
    def test(key,m,x):
        matches(by.at[(*key,m),'value'],x)
    for label in sizes:
        with load(label) as f:
            y=f['s'][1:].astype('d')
            red=np.maximum.reduce([abs(y[...,7])/float(np.float32(.72)),abs(y[...,0])/1.5,y[...,6]/float(np.float32(1.1))])>=1
        for seed in seeds:
            for k in range(4):
                for r in range(2 if label in big else 1):
                    with load(f'{label}_{seed}_{k}_{r}') as f:
                        key=('open',['normal','transpose'][r],label,seed,names[k],'all')
                        for metric,p,truth in [('one',f['p'],y),('ten',f['o'],y[np.arange(9,200,10)])]:
                            matches(p.shape,truth.shape)
                            test(key,metric,np.linalg.norm(p-truth)/np.sqrt(truth.size))
                        pos=f['r'][red];neg=f['r'][~red]
                        test(key,'auc',mannwhitneyu(pos.astype(float),neg.astype(float),method='asymptotic').statistic/(len(pos)*len(neg)))
            if label in big+trees:
                with load(f'track_{seed}_{label}') as f:
                    for k in range(5):
                        key=('track','PostureTrack',label,seed,names[k],'all')
                        test(key,'mse',np.mean(np.square(f['data'][:,k].astype('d')-f['target']).mean(2)))
                        test(key,'red',np.count_nonzero(f['red'][:,k])/f['red'][:,k].size)
            if label in big+small+trees:
                with load(f'walk_{seed}_{label}') as f:
                    mask=np.array([np.array_equal(x,y.T) for x,y in zip(*f['g'][:2])])
                    for i in range(8):
                        key=('walk',[oracle,end][i%2],label,seed,names[i//2],'all')
                        v=f['data'][:,i].astype('d')
                        test(key,'speed',np.sum(v[300:])/7200)
                        test(key,'mm',np.mean(v.sum(0))/50)
                        test(key,'red',np.count_nonzero(f['red'][:,i])/f['red'][:,i].size)
                        test(key,'forward',np.mean(v.sum(0)>0))
                        if label not in trees and mask.any():
                            test((*key[:-1],'reverse'),'speed',np.mean(v[300:,mask]))
    # Reconstruct suites directly from per-size values.
    values={}
    for row in d['per_seed'].itertuples():
        labs={'Scale':big,'Reversed-Scale':big,'InDist':small if row.task=='walk' else ['C2']+small,'Pooled':small+big}.get(row.suite,[row.suite])
        w=0;total=0
        for label in labs:
            ix=(row.task,row.arm,label,row.seed,row.model,row.group,row.metric)
            if ix in by.index:
                n=by.at[ix,'bodies'];total+=n*by.at[ix,'value'];w+=n
        assert w==row.bodies
        matches(total/w,row.value)
        key=(row.task,row.arm,row.suite,row.model,row.group,row.metric)
        values.setdefault(key,{})[row.seed]=total/w
    def vector(key):return np.array([values[key][s] for s in seeds])
    for row in d['summary'].itertuples(index=False,name=None):
        v=vector(row[:6])
        matches([v.mean(),*t.interval(.95,4,loc=v.mean(),scale=np.std(v,ddof=1)/np.sqrt(5))] if v.std() else [v.mean()]*3,row[-3:])
    ps=[]
    for row in d['contrasts'].itertuples(index=False,name=None):
        a,b,c,m,g,h,ref=row[:7]
        x=vector(row[:6])
        y=vector((a,'normal','Scale',names[0],g,h) if ref=='B1-normal' else (a,b,c,ref,g,h))
        if np.array_equal(x,y):est=[0,0,0,1]
        else:
            stat=ttest_rel(x,y)
            est=[x.mean()-y.mean(),*stat.confidence_interval(),stat.pvalue]
        matches(est,row[7:11])
        ps.append(est[-1])
    maximum=0
    for j,i in enumerate(sorted(range(101),key=ps.__getitem__)):
        maximum=max(maximum,min(1,(101-j)*ps[i]))
        matches(maximum,d['contrasts'].holm.iloc[i])
def manifest():
    return sorted(p for root in ['.','figures','raw','results'] for p in Path(root).iterdir() if p.is_file() and p.name!='checksums.sha256')
def verify():
    assert __debug__
    listed={Path(p):h for h,p in map(str.split,Path('checksums.sha256').read_text().splitlines())}
    assert sorted(listed)==manifest()
    for p,h in listed.items():assert sha(p)==h,p
    with torch.cuda.stream(torch.cuda.Stream()):
        audit=run()
    assert audit==json.load(open('results/audit.json'))
    d=compute()
    for key,frame in d.items():
        actual=pd.read_csv('results/'+key+'.csv',float_precision='round_trip')
        pd.testing.assert_frame_equal(frame,actual,check_exact=True,check_dtype=False)
    independent(d)
    assert report(d,audit)==Path('REPORT.md').read_text()
    Image.open('figures/b6_symmetric_norm_prior.png').verify()
    check_mode()
    print('PASS',len(listed),'SHA-256 files,',len(d['contrasts']),'paired contrasts,',audit)
if __name__=='__main__':verify()
