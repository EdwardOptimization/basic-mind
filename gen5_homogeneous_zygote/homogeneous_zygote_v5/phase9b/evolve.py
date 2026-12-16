"""Replayable integer selection. Reproduction sees only the sum of positive terminal surpluses."""
import argparse, ctypes as ct, hashlib, json, os, time
from pathlib import Path
import numpy as np
from probe import check, trial

POP, WORLDS, GENS, SITES = 128, 16, 128, 4
STATS = "surplus steps soft hard births lost cells links acid rent remaining hurt crushed breach".split()
MASK = (1 << 32)-1
FIELDS = dict(pop=(6,POP,80), totals=(6,POP,len(STATS)), ledgers=(6,32), samples=(6,32))
TYPES = dict(pop=np.uint8, totals=np.int64, ledgers=np.uint8, samples=np.uint8)


def digest(x):
    return hashlib.sha256(x).hexdigest()


def rand(seed, shape):
    # The raw PCG stream plus explicit integer arithmetic fixes all draws across NumPy versions.
    raw = np.random.PCG64(seed).random_raw(shape)
    return (raw >> 32).astype(np.uint32)


def start(site):
    raw=rand(1910002311+site,(POP,80))
    return ((raw>>25).astype(np.int16)-64).astype(np.int8).view(np.uint8)


def select(p, R, generation, site):
    size=len(p)
    order=np.argsort(-R,kind='stable')
    k=min(16, int(np.sum(R>0)))
    if k==0:
        return start(1000000+1000*site+generation)[:size]
    v=p.view(np.int8).astype(np.int16)
    seed=3920049127+site*100000+generation*16
    parents=order[rand(seed,(2,size))%k]
    swap=(rand(seed+1,(size,80))>>31).astype(bool) & ((rand(seed+2,(size,1))%4)==0)
    x=np.where(swap,v[parents[1]],v[parents[0]])
    mask=rand(seed+3,x.shape)%10000
    fine=(rand(seed+4,x.shape)%7).astype(np.int16)-3
    broad=(rand(seed+5,x.shape)%49).astype(np.int16)-24
    reset=(rand(seed+6,x.shape)>>24).astype(np.int16)-128
    child=np.where(mask<62,reset,np.clip(x+np.where(mask<305,broad,np.where(mask<1175,fine,0)),-128,127))
    child[:min(k,4)]=v[order[:min(k,4)]]
    return child.astype(np.int8).view(np.uint8)


# C8 and C9 use the same founder byte streams, seasonal addresses, seats
# and mutation streams. The in-scale reference has no parent exchange.
ARMS=('E8_C8','E9_C8','E8_C9','E9_C9','Unicell','InScale')
CAPS=(16,16,16,16,1,256)
ENV=(0,1,0,1,1,1)
BINS=('old','split','large')
BLOCKS=((0,1),(2,3,4),(5,))
def schedule(site,gen,rows=POP,nw=WORLDS):
    assert 1<=site<=4 or 100<=site<=150
    base=(1820000000+site*100000 if site<100 else 1813000000+(site-100)*100000)+gen*256
    assert nw%2==0 and nw<=256
    order=np.argsort(rand(base,(nw,rows)),axis=1,kind='stable')
    args=np.empty((nw,rows//4,5),np.int32)
    args[:,:,0]=(base+np.arange(nw))[:,None]
    args[:,:,1]=(3+np.arange(nw)%2)[:,None]
    args[:,:,2]=(rand(base+1,(nw,rows//4))&0x7fffffff).astype(np.int32)
    return order,args

def libs(path):
    return [ct.CDLL(str(Path(path).resolve()/(name+'.so'))) for name in BINS]

def one_batch(populations,sites,gen,arms,lib,name,nw=WORLDS):
    inputs=[];specs=[];ranks=[]
    for pop,site in zip(populations,sites):
        order,spec=schedule(site,gen,pop.shape[1],nw)
        ranks.append(np.argsort(order,axis=1))
        for arm in arms:
            inputs.append(pop[arm][order])
            spec[:,:,3]=CAPS[arm];spec[:,:,4]=ENV[arm]
            specs.append(spec.copy())
    raw=trial(lib,name,np.ascontiguousarray(inputs).reshape(-1,80),np.ascontiguousarray(specs).reshape(-1,5))
    assert np.all(raw[:,0]==np.maximum(raw[:,10]-41000,0)) and raw[:,10].min()>=0
    assert np.all(raw[:,6]==1+raw[:,4]-raw[:,5])
    raw=raw.reshape(len(sites),len(arms),nw,-1,len(STATS))
    assert np.all(raw[:,:,:,:,6]<=np.array(CAPS)[list(arms)][None,:,None,None])
    return np.array([np.take_along_axis(slab,rank[None,:,:,None],axis=2) for slab,rank in zip(raw,ranks)])

def assess(libs,name,pops,sites,g):
    y=np.concatenate([one_batch(pops,sites,g,arms,lib,name) for arms,lib in zip(BLOCKS,libs)],axis=1)
    def fingerprint(x):
        return np.stack([np.frombuffer(hashlib.sha256(u.tobytes()).digest(),np.uint8) for u in x.reshape(len(sites)*6,-1)]).reshape(len(sites),6,32)
    return y.sum(2,dtype=np.int64),fingerprint(y),fingerprint(y[:,:,g%WORLDS,:32])

def generation(p,t,g,site):
    return np.stack([select(x,r[:,0],g,site) for x,r in zip(p,t)])

def training(sites,folder,so,worker):
    folder.mkdir(exist_ok=False,parents=True)
    ll=libs(so)
    tests=[check(str(Path(so).resolve()/(n+'.so')),k) for n,k in zip(BINS,[512,4096,128])] if worker=='evaluate' else []
    env=dict(utc_start=time.time(),sites=sites,tests=tests,worker=worker,ticks=[])
    book=[{k:np.empty((GENS,*v),TYPES[k]) for k,v in FIELDS.items()} for site in sites]
    pop=[np.stack([start(i)]*6) for i in sites]
    for g in range(GENS):
        t=time.time()
        sums,hashes,sub=assess(ll,worker,pop,sites,g)
        for k,i in enumerate(sites):
            for key,v in zip(FIELDS,(pop[k],sums[k],hashes[k],sub[k])):book[k][key][g]=v
            pop[k]=generation(pop[k],sums[k],g,i)
        elapsed=time.time()-t
        env['ticks'].append([g,t,elapsed,int(sums[:,:,:,1].sum())])
        if g%8==0 or g==GENS-1:
            print('gen',g,'sec',round(elapsed,3),'mean best',sums[:,:,:,0].max(2).mean(0)/WORLDS,flush=True)
    env['utc_end']=time.time()
    for i,b in zip(sites,book):np.savez_compressed(folder/f'island_{i}.npz',**b)
    (folder/'receipt.json').write_text(json.dumps(env,sort_keys=True,indent=2)+'\n')

if __name__=='__main__':
    import sys
    training(list(map(int,sys.argv[1].split(','))),Path(sys.argv[2]),sys.argv[3],sys.argv[4])
