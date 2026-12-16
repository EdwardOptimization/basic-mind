"""Replayable integer selection. Reproduction sees only the sum of positive terminal surpluses."""
import argparse, ctypes as ct, hashlib, json, os, time
from pathlib import Path
import numpy as np
from probe import trial

POP, WORLDS, GENS, SITES = 64, 4, 40, 8
STATS = "surplus steps income loss births lost cells links absorbed rent remaining hurt hits motor".split()
MASK = (1 << 32)-1
FIELDS = dict(pop=(6,POP,80), totals=(6,POP,len(STATS)), ledgers=(6,32), samples=(6,32),energy=(6,POP,2))
TYPES = dict(pop=np.uint8, totals=np.int64, ledgers=np.uint8, samples=np.uint8,energy=np.int64)


def digest(x):
    return hashlib.sha256(x).hexdigest()


def rand(seed, shape):
    # The raw PCG stream plus explicit integer arithmetic fixes all draws across NumPy versions.
    raw = np.random.PCG64(seed).random_raw(shape)
    return (raw >> 32).astype(np.uint32)


def start(site):
    raw=rand(151018253+site,(POP,80))
    return ((raw>>25).astype(np.int16)-64).astype(np.int8).view(np.uint8)


def select(p, R, generation, site):
    size=len(p)
    order=np.argsort(-R,kind='stable')
    k=min(16, int(np.sum(R>0)))
    if k==0:
        return start(1000000+1000*site+generation)[:size]
    v=p.view(np.int8).astype(np.int16)
    seed=351016719+site*100000+generation*16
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


ARMS=('Load','PriorKernel','CleanNew','CleanPrior','Unicell','InScale')
CAPS=(16,16,16,16,1,256)
BINS=('tidal','old','large')
def schedule(site,gen,rows=POP,nw=WORLDS):
    assert 1<=site<=8
    base=1610000000+site*100000+gen*256
    assert nw%2==0 and nw<=256
    order=np.argsort(rand(base,(nw,rows)),axis=1,kind='stable')
    args=np.empty((nw,rows//4,5),np.int32)
    args[:,:,0]=(base+np.arange(nw))[:,None]
    args[:,:,1]=(1+np.arange(nw)%4)[:,None]
    args[:,:,2]=(rand(base+1,(nw,rows//4))&0x7fffffff).astype(np.int32)
    return order,args

def libs(path):
    return [ct.CDLL(str(Path(path).resolve()/(name+'.so'))) for name in BINS]

def assess(ll,pops,sites,g,nw=WORLDS):
    size=pops[0].shape[1]
    y=np.empty((len(sites),6,nw,size,len(STATS)),np.int32)
    queues=[[] for _ in ll]
    for k,site in enumerate(sites):
        order,spec=schedule(site,g,size,nw)
        for arm,cap in enumerate(CAPS):
            for w in range(nw):
                # All treatments have matched competition groups, body draws and seeds.
                tool=2 if arm==5 else int(arm in (1,3))
                z=spec[w].copy();z[:,3]=cap;z[:,4]=int(arm not in (2,3))
                if arm in (2,3):z[:,1]=3+w%2
                elif g<GENS and g%8==7 and w==0:z[:,1]=0
                queues[tool].append((k,arm,w,order[w],z))
    for lib,queue in zip(ll,queues):
        dna=np.stack([pops[k][a][ix] for k,a,w,ix,z in queue]).reshape(-1,80)
        spec=np.stack([z for *_,z in queue]).reshape(-1,5)
        v=trial(lib,'evaluate',dna,spec).reshape(len(queue),size,-1)
        for (k,a,w,ix,z),b in zip(queue,v):y[k,a,w,ix]=b
    assert np.array_equal(y[...,0],np.maximum(0,y[...,10]-41000))
    assert np.all(y[...,6]==1+y[...,4]-y[...,5])
    assert np.all(y[...,6]<=np.array(CAPS)[None,:,None,None])
    return y
def fingerprint(y):
    return np.array([[np.frombuffer(hashlib.sha256(a.tobytes()).digest(),np.uint8) for a in x] for x in y])
def split_energy(y,g):
    a=y[:,:,:,0].astype(np.int64)
    return np.stack((a[:,:2].sum(1),a[:,2:].sum(1)),axis=-1)

def fitness(e):
    return e.sum(-1)

def generation(p,e,g,site):
    return np.stack([select(x,r,g,site) for x,r in zip(p,fitness(e))])

def training(sites,folder,so,worker):
    folder.mkdir(exist_ok=False,parents=True)
    ll=libs(so)
    assert worker=="evaluate" and sites in ([1,2,3,4,5],[6,7,8])
    env=dict(utc_start=time.time(),sites=sites,worker=worker,ticks=[])
    book=[{k:np.empty((GENS,*v),TYPES[k]) for k,v in FIELDS.items()} for site in sites]
    pop=[np.stack([start(i)]*6) for i in sites]
    for g in range(GENS):
        t=time.time()
        y=assess(ll,pop,sites,g);sums=y.sum(2,dtype=np.int64);hashes=fingerprint(y);sub=fingerprint(y[:,:,g%WORLDS,:32])
        for k,i in enumerate(sites):
            e=split_energy(y[k],g)
            for key,v in zip(FIELDS,(pop[k],sums[k],hashes[k],sub[k],e)):book[k][key][g]=v
            pop[k]=generation(pop[k],e,g,i)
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
