"""Pure electrical diagnostic, including a same-history sign inversion."""
import numpy as np, io, hashlib
from inference import test

def switch_scores(raw,rows=None):
    a=np.loadtxt(io.BytesIO(raw),delimiter=',',skiprows=1,dtype=np.int64)
    assert a.shape==(3*256*2*2*8,8)
    a=a.reshape(3,256,2,2,8,8)
    h,j,off,epoch,block=np.indices(a.shape[:-1])
    for i,q in enumerate([h,62000000+h*10000+j,off,epoch,block,32*(2+h+(h==2))]):
        np.testing.assert_array_equal(a[...,7 if i==5 else i],q)
    # Percentile bootstrap resamples a whole seed including all counterfactuals.
    # Identical draws across shapes are intentional, with columnwise Bonferroni.
    u=[];report=[]
    for k,shape in enumerate(((5,2),(13,3),(23,5))):
        for ep in range(2):
            b=a[k,:,:,ep]
            first=b[:,0,:2,5].sum(1)
            late=b[:,0,-2:,5].sum(1)
            frozen=b[:,1,-2:,5].sum(1)
            reverse=b[:,0,-2:,6].sum(1)
            scale=1/(64*shape[1])
            prefix=f'switch/{shape[0]}to{shape[1]}/epoch{ep+1}'
            for name,d in [('late_minus_early',late-first),('late_minus_fixed',late-frozen),('late_minus_reverse',late-reverse)]:
                u.append(d*scale)
                if rows is not None:rows.append(test(prefix+'/'+name,'switch',d,scale,False))
            report.append(dict(label=prefix,first=float(first.mean()*scale),late=float(late.mean()*scale),
                            frozen=float(frozen.mean()*scale),reverse=float(reverse.mean()*scale)))
    rng=np.random.default_rng(9142036)
    weights=rng.multinomial(256,np.full(256,1/256),size=20000).astype('f8')
    lower=np.quantile(weights@np.array(u).T/256,.05/18,axis=0,method='lower').reshape(-1,3)
    for d,q in zip(report,lower):
        d.update(lower=q.tolist(),ok=bool(q.min()>0))
    n=sum(d['ok'] for d in report)
    return dict(bootstrap=20000,worlds_per_shape=256,alpha=.05/18,units=report,hits=n,passed=n>=4,sha256=hashlib.sha256(raw).hexdigest())

if __name__=='__main__':
    import sys,json
    print(json.dumps(switch_scores(open(sys.argv[1],'rb').read()),indent=2))
