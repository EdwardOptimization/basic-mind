"""Random tape and its lossless binary interface. No sampling at import."""
from itertools import combinations,product
import math
import numpy as np
from guard import OUT,read,sha,exclusive
from layout import num_u,age,LOADS
from keys import BLOCKS

def dictionary():
    eye=np.eye(4,dtype=np.float64)
    a=np.stack([*eye,*[np.array((1,*s),dtype=np.float64)*0.5 for s in product((-1,1),repeat=3)],
                *[eye[i]+v*eye[j] for i,j in combinations(range(4),2) for v in (-1,1)]])
    return a/np.linalg.norm(a,axis=1)[:,None]

def orthogonal(g):
    q,r=np.linalg.qr(g.standard_normal((4,4)))
    d=np.sign(np.diag(r))
    assert np.all(d!=0)
    return q*d[None,:]

def f4_checks():
    data=dictionary()
    expect_dot=1/math.sqrt(2)
    expect_l2=math.sqrt(2-math.sqrt(2))
    out=[]
    rng=np.random.Generator(np.random.PCG64(4801))
    for q in [np.eye(4)]+[orthogonal(rng) for _ in range(8)]:
        k=data@q.T
        x,y=np.triu_indices(24,1)
        dist=np.concatenate((k[x]+k[y],k[x]-k[y]))
        dot=np.abs((k[x]*k[y]).sum(1)).max()
        l2=np.linalg.norm(dist,axis=1).min()
        l1=np.abs(dist).sum(1).min()
        assert np.max(np.abs(np.linalg.norm(k,axis=1)-1))<=1e-12
        assert abs(dot-expect_dot)<=1e-12 and abs(l2-expect_l2)<=1e-12 and l1>=expect_l2-1e-12
        out.append([float(dot),float(l2),float(l1)])
    # For fixed observed edge identity, a single sign and any visit/flip do not predict the unseen sign.
    for observed in range(3):
        hist=np.zeros((2,2,2,2),np.int32)
        for v in product((-1,1),repeat=3):
            for side,flip in product((-1,1),repeat=2):
                hist[int(v[observed]*side*flip>0),
                     int(side>0),int(flip>0),int(math.prod(v)>0)]+=1
        assert (hist==2).all()
    return dict(f4_checks=out,columns=['max_abs_dot','min_signed_l2','min_signed_l1'],
                exact=['1/sqrt(2)','sqrt(2-sqrt(2))'],tolerance=1e-12,
                counterexample=dict(order=['v(0,j)','v(0,a)','v(1,a)'],earlier_sign_flip=[[1,1,1],[-1,1,1]],
                    unseen=[1,-1],last_visit_and_spectrum_equal=True,conditioned_counts=[2,2]))

def world_type(m,train=False):
    return np.dtype([('demo','<f8',(1 if train else 2,age(m),11)),
                     ('demo_food_side','<f8',(1 if train else 5,age(m))),
                     ('query','<f8',(num_u(m)+1,48,10)),('query_food_side','<f8',(2,num_u(m)+1))],
                    align=False)

def signals(g,keys,ids,flip,context,swap,duration):
    clean=flip[:,None]*keys[ids]
    both=np.concatenate((-clean,clean),axis=1)[:,None,:]
    light=both+g.uniform(-.02,.02,size=(len(ids),duration,8))
    u=np.eye(2)[context^swap]
    return np.concatenate((light,np.broadcast_to(u[:,None,:],(len(ids),duration,2))),axis=2)

def signed(g,count):
    return 2*g.integers(0,2,size=count,dtype=np.int64)-1

def fill(g,gi,basis,swap,m,row,train):
    # One independent draw stream per world. Train-Indep consumes only unseen labels.
    idx=g.choice(24,size=m,replace=False)
    k=basis[idx]
    a=int(g.integers(m))
    js=np.delete(np.arange(m),a)
    obs=signed(g,m+1)
    r=obs[-1]*obs[a]
    sh=np.stack((obs[:m],obs[:m]*r))
    ind=sh.copy()
    ind[1,js]=signed(gi,m-1)
    assert ind[1,a]==sh[1,a]==obs[-1] and (ind[0]==sh[0]).all()
    seen=int(g.choice(js))
    qids=np.r_[seen,g.choice(js,size=num_u(m),replace=False)]
    qc=np.ones(len(qids),dtype=np.int64)
    qc[0]=0
    qflip=signed(g,len(qids))
    row['query']=signals(g,k,qids,qflip,qc,swap,48)
    for e,truth in enumerate((sh,ind)):
        row['query_food_side'][e]=qflip*truth[qc,qids]
    meta=dict(M=m,axis_ids=idx.tolist(),anchor=a,observed=obs.tolist(),
              shared=sh.tolist(),independent=ind.tolist(),match_in=(ind[1]==sh[1]).astype(int).tolist(),
              query_ids=qids.tolist(),query_flip=qflip.tolist(),queried_matches=(sh[qc,qids]==ind[qc,qids]).astype(int).tolist())
    for full in range(1 if train else 2):
        count=2*m if full else m+1
        edges=g.permutation(np.arange(2*m) if full else np.r_[np.arange(m),m+a])
        face,ids=divmod(edges,m)
        flip=signed(g,count)
        guide=signed(g,count)
        t0=18*(2*m-count)
        times=t0+np.arange(count)[:,None]*18+np.arange(16)
        field=row['demo'][full]
        field[times,:10]=signals(g,k,ids,flip,face,swap,16)
        field[times,10]=guide[:,None]
        targets=row['demo_food_side']
        side=flip*sh[face,ids]
        if full:
            targets[3,times]=side[:,None]
            targets[4,times]=(flip*ind[face,ids])[:,None]
        else:
            assert np.array_equal(side,flip*ind[face,ids])
            targets[0,times]=side[:,None]
            if not train:
                targets[2,times]=(side*np.where(face==1,-1,1))[:,None]
                assert (targets[1]==0).all() and np.count_nonzero(targets[2]!=targets[0])==16
        meta['full' if full else 'limited']=dict(edges=edges.tolist(),flip=flip.tolist(),guide=guide.tolist())
    return meta

def tapes(stage):
    # Entry checked by both supervisor and worker. Static key registration never calls this.
    assert stage in ('train','dev','fresh')
    if stage=='fresh':
        lock=OUT/'RECHECK_LOCK.json'
        assert lock.stat().st_mode&0o777==0o444 and read(lock)['mode'] in ('anchor_only','selected')
        budget=read(OUT/'RESERVE.json')
        assert budget['open'] and budget['lock_sha256']==sha(lock)
    train=stage=='train'
    base,end=BLOCKS['train_shared' if train else stage]
    n=end-base+1
    loads=(2,4) if train else LOADS
    records={m:np.zeros(n,dtype=world_type(m,train)) for m in loads}
    maps=[]
    axes=dictionary()
    for w in range(n):
        g=np.random.Generator(np.random.PCG64(base+w))
        gi=np.random.Generator(np.random.PCG64(BLOCKS['train_indep'][0]+w)) if train else g
        q=orthogonal(g)
        assert abs(q.T@q-np.eye(4)).max()<1e-12
        swap=int(g.integers(2))
        info=dict(w=w,seed=base+w,ctx_swap=swap,Q=q.tolist(),load={})
        for m in loads:
            info['load'][str(m)]=fill(g,gi,axes@q.T,swap,m,records[m][w],train)
        maps.append(info)
    return maps,records

def world_io(stage,verify=False):
    folder=OUT/stage
    maps,records=tapes(stage)
    p=folder/'worlds.json'
    if verify:assert read(p)==maps
    else:exclusive(p,maps)
    for m,data in records.items():
        q=folder/f'M{m}.bin'
        if verify:
            assert q.stat().st_size==data.nbytes and q.read_bytes()==data.tobytes()
        else:
            with q.open('xb') as f:data.tofile(f)
            q.chmod(0o444)
    return {f.name:sha(f) for f in [p]+[folder/f'M{m}.bin' for m in records]}

