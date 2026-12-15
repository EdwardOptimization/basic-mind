"""One-sided paired sign randomization on whole worlds with Holm FWER control.
No floating-point ties in the treatment differences or the permutations.
"""
import hashlib, math
import numpy as np
BUDGET=100000
X=np.array([0,2,4,6,7,8],dtype=np.int64)
C=X*len(X)-X.sum()
DEN=int(C@X)
SIGN=1-2*((np.arange(256)[:,None]>>np.arange(8))&1)
def flip(d,name):
    d=np.asarray(d,dtype=np.int64)
    target=int(d.sum()); a=np.abs(d[d!=0])
    if not len(a):return 1.,1
    if len(a)<=16:
        u=np.array([0],dtype=np.int64)
        for v in a:u=np.concatenate([u+v,u-v])
        return float((u>=target).mean()),len(u)
    # Eight Rademachers per byte. An independent fixed stream for each contrast.
    seed=int(hashlib.sha256(('8C/sign/v1/'+name).encode()).hexdigest()[:16],16)
    rng=np.random.default_rng(seed)
    k=(len(a)+7)//8
    table=np.pad(a,(0,8*k-len(a))).reshape(k,8)@SIGN.T
    count=0
    for j in range(0,BUDGET,10000):
        signs=rng.integers(256,size=(k,min(10000,BUDGET-j)),dtype=np.uint8)
        count+=int((table[np.arange(k)[:,None],signs].sum(0)>=target).sum())
    return (count+1.)/(BUDGET+1.),BUDGET

def test(name,block,d,unit=1.,required=True):
    assert d.ndim==1 and d.dtype.kind=='i' and np.isfinite(unit) and unit>0
    p,n=flip(d,name)
    return dict(name=name,block=block,required=required,n=len(d),effect=float(d.mean()*unit),
                se=float(d.std(ddof=1)*unit/np.sqrt(len(d))),wins=int((d>0).sum()),ties=int((d==0).sum()),
                losses=int((d<0).sum()),draws=n,p=p)

def holm(rows):
    assert len({r['name'] for r in rows})==len(rows)
    q=0.
    for k,r in enumerate(sorted(rows,key=lambda v:v['p'])):
        q=max(q,min(1.,r['p']*(len(rows)-k)))
        r['holm']=q
        r['pass']=q<.05 and r['effect']>0
    return rows

def change(panel,a):
    # Matched exposure: dead participants contribute zero differences, denominator all births.
    h=a['hard']-2*a['first_hard'];avoid=2*a['first_acid']-a['acid']
    return [test(panel+'/net_late_minus_early','adaptation',(h+avoid)*a['alive'],12000/384),
            test(panel+'/toxic_avoidance','adaptation',avoid*a['alive'],1/384)]

def growth(name,v,which,main=True):
    rows=[]
    for field in ['R','hard']:
        a=v[field]
        if len(a)==6:
            rows.append(test(name+'/slope/'+field,which,C@a,1/DEN,main))
        for i,j,p,q in [(16,64,-3 if len(a)==3 else 2,-2 if len(a)==3 else 3),
                        (64,256,-2 if len(a)==3 else 3,-1)]:
            rows.append(test(f'{name}/{i}_to_{j}/'+field,which,a[q]-a[p],1,main))
    return rows
