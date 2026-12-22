"""Exact conditional signed-rank distribution, including tied magnitudes."""
import runtime
import numpy as np
import design as d

def exact(delta):
    assert np.isfinite(delta).all()
    x=delta[delta!=0]
    a=np.abs(x)
    ranks=1+(a[:,None]<a).sum(0)+(a[:,None]<=a).sum(0)
    n=len(x)
    assert ranks.sum()==n*(n+1)
    pos=int(ranks[x>0].sum())
    neg=n*(n+1)-pos
    dist=np.array([1],dtype=np.int64)
    for r in ranks:
        dist=np.pad(dist,(0,r))+np.pad(dist,(r,0))
    assert dist.sum()==2**n
    return n,pos/2,neg/2,min(1.,2*int(dist[:min(pos,neg)+1].sum())/2**n)

def family(seed):
    rows=[]
    for block,m,left,right in d.tests:
        a,b=seed[m][[d.groups.index(g) for g in (left,right)]]
        assert a.shape==b.shape==(32,)
        diff=a-b
        if m=='waypoint_pass':
            diff=(np.rint(5*a)-np.rint(5*b))/5
        n,wp,wm,p=exact(diff)
        rows.append(dict(block=block,metric=m,contrast=left+' - '+right,left=left,right=right,
                         n=32,nonzero=n,mean_left=a.mean(),mean_right=b.mean(),
                         mean_delta=diff.mean(),median_delta=np.median(diff),Wplus=wp,Wminus=wm,p_exact=p))
    adj=0.
    for j,r in enumerate(sorted(rows,key=lambda r:r['p_exact'])):
        adj=min(1.,max(adj,(74-j)*r['p_exact']))
        r.update(p_holm=adj,reject=int(adj<=.05))
    return rows
