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

def world_type(m):
    return np.dtype([('demo','<f8',(2,age(m),11)),('demo_food_side','<f8',(5,age(m))),
                     ('query','<f8',(num_u(m)+1,48,10)),('query_food_side','<f8',(2,num_u(m)+1))],align=False)
LONG_TYPE=np.dtype([('query','<f8',(23,48,10)),('query_food_side','<f8',(2,23))])
def signals(g,keys,ids,flip,context,swap,duration):
    clean=flip[:,None]*keys[ids]
    both=np.concatenate((-clean,clean),axis=1)[:,None,:]
    light=both+g.uniform(-.02,.02,size=(len(ids),duration,8))
    u=np.eye(2)[context^swap]
    return np.concatenate((light,np.broadcast_to(u[:,None,:],(len(ids),duration,2))),axis=2)

def signed(g,count):
    return 2*g.integers(0,2,size=count,dtype=np.int64)-1

def stream(seed,*address):
    # Addresses are spawn keys under a single registered parent, not new world seeds.
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed,spawn_key=address)))

def new_pair(seed,m,basis,swap,pair,longpair):
    g=stream(seed,m,0)
    idx=g.choice(24,size=m,replace=False)
    k=basis[idx]
    a=int(g.integers(m))
    js=np.delete(np.arange(m),a)
    v0=signed(g,m)
    seen=int(g.choice(js))
    qids=np.r_[seen,g.choice(js,size=num_u(m),replace=False)]
    qctx=np.ones(len(qids),dtype=np.int64)
    qctx[0]=0
    both=longpair is not None
    if both:
        assert m==24
        order=stream(seed,m,3).permutation(js)
        assert sorted(order)==js.tolist()
    sub=[]
    truths=[]
    for child,r in enumerate((1,-1)):
        sh=np.stack([v0,r*v0])
        ind=sh.copy()
        ind[1,js]=signed(stream(seed,m,child+1,0),m-1)
        assert (sh[0]==ind[0]).all() and ind[1,a]==sh[1,a]
        truths.append((sh,ind))
        row=pair[child]
        ai={}
        def fill_query(face,j):
            # An identical query in A and B has identical spectrum and target.
            if (face,j) not in ai:
                rng=stream(seed,m,child+1,1,face,j)
                flip=signed(rng,1)
                sig=signals(rng,k,np.array([j]),flip,np.array([face]),swap,48)
                ai[face,j]=(int(flip[0]),sig[0])
            return ai[face,j]
        def populate(out,contexts,items):
            flips=[]
            for t,(c,j) in enumerate(zip(contexts,items)):
                fp,light=fill_query(int(c),int(j))
                out['query'][t]=light
                flips.append(fp)
                for e,rule in enumerate((sh,ind)):out['query_food_side'][e,t]=fp*rule[c,j]
            return flips
        sub.append(dict(r=r,shared=sh.tolist(),independent=ind.tolist(),match_in=(ind[1]==sh[1]).astype(int).tolist(),
            query_flip=populate(row,qctx,qids),queried_matches=(sh[qctx,qids]==ind[qctx,qids]).astype(int).tolist()))
        if both:
            sub[child]['sequence_flip']=populate(longpair[child],np.ones(len(order),int),order)
            for qi,j in enumerate(qids[1:],1):
                t=int(np.flatnonzero(order==j)[0])
                assert np.array_equal(row['query'][qi],longpair[child]['query'][t])
                assert np.array_equal(row['query_food_side'][:,qi],longpair[child]['query_food_side'][:,t])
    meta=dict(M=m,axis_ids=idx.tolist(),anchor=a,v0=v0.tolist(),query_ids=qids.tolist(),sub=sub)
    if both:meta['sequence']=order.tolist()
    for full in (0,1):
        n=2*m if full else m+1
        edges=g.permutation(np.arange(2*m) if full else np.r_[np.arange(m),m+a])
        face,ids=divmod(edges,m)
        flip=signed(g,n)
        guide=signed(g,n)
        t0=18*(2*m-n)
        times=t0+np.arange(n)[:,None]*18+np.arange(16)
        light=signals(g,k,ids,flip,face,swap,16)
        for child,(sh,ind) in enumerate(truths):
            field=pair[child]['demo'][full]
            field[times,:10]=light
            field[times,10]=guide[:,None]
            targets=pair[child]['demo_food_side']
            side=flip*sh[face,ids]
            if full:
                targets[3,times]=side[:,None]
                targets[4,times]=(flip*ind[face,ids])[:,None]
            else:
                assert np.array_equal(side,flip*ind[face,ids])
                targets[0,times]=side[:,None]
                targets[2,times]=(side*np.where(face==1,-1,1))[:,None]
                assert (targets[1]==0).all() and np.count_nonzero(targets[2]!=targets[0])==16
        # Pre-data stratum membership is determined by this order only.
        distinct=list(dict.fromkeys(ids.tolist()))
        assert len(distinct)==m
        meta['full' if full else 'limited']=dict(edges=edges.tolist(),flip=flip.tolist(),guide=guide.tolist(),
                                                 first_distinct=distinct)
    assert pair[0]['demo'].tobytes()==pair[1]['demo'].tobytes()
    assert np.array_equal(pair[0]['demo_food_side'][0],pair[1]['demo_food_side'][2])
    return meta

def tapes(stage,include_B):
    assert stage in ('dev','fresh')
    if stage=='fresh':
        path=OUT/'RECHECK_LOCK.json'
        assert path.stat().st_mode&0o777==0o444
        locked=read(path)
        r=read(OUT/'RESERVE.json')
        assert r['open'] and r['lock_sha256']==sha(path)
        assert bool(locked['slices']['B'])==include_B
    base,end=BLOCKS[stage]
    assert end-base==127
    data={f'M{m}.bin':np.zeros(256,dtype=world_type(m)) for m in LOADS}
    if include_B:data['sequence.bin']=np.zeros(256,dtype=LONG_TYPE)
    maps=[]
    for w in range(128):
        seed=base+w
        g=stream(seed,0)
        q=orthogonal(g)
        assert abs(q.T@q-np.eye(4)).max()<1e-12
        swap=int(g.integers(2))
        info=dict(w=w,seed=seed,ctx_swap=swap,Q=q.tolist(),load={})
        basis=dictionary()@q.T
        for m in LOADS:
            sl=slice(2*w,2*w+2)
            l=data['sequence.bin'][sl] if include_B and m==24 else None
            info['load'][str(m)]=new_pair(seed,m,basis,swap,data[f'M{m}.bin'][sl],l)
        maps.append(info)
    return maps,data

def world_io(stage,include_B,verify=False):
    folder=OUT/stage
    maps,records=tapes(stage,include_B)
    p=folder/'worlds.json'
    if verify:assert read(p)==maps
    else:exclusive(p,maps)
    for name,data in records.items():
        q=folder/name
        if verify:
            assert q.stat().st_size==data.nbytes and q.read_bytes()==data.tobytes()
        else:
            with q.open('xb') as f:data.tofile(f)
            q.chmod(0o444)
    return {f.name:sha(f) for f in [p]+[folder/name for name in records]}

