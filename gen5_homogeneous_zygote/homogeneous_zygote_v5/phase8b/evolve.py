"""Replayable integer selection. Reproduction sees only the sum of positive terminal surpluses."""
import argparse, ctypes as ct, hashlib, json, os, time
from pathlib import Path
import numpy as np
from probe import check, trial

POP, WORLDS, GENS, SITES = 96, 64, 128, 8
STATS = "surplus steps fractures starvation births lost cells links pellets rent remaining touches".split()
MASK = (1 << 32)-1
FIELDS = dict(pop=(2,POP,16), totals=(2,POP,len(STATS)), ledgers=(2,32))
TYPES = dict(pop=np.uint8, totals=np.int64, ledgers=np.uint8)


def digest(x):
    return hashlib.sha256(x).hexdigest()


def rand(seed, shape):
    # The raw PCG stream plus explicit integer arithmetic fixes all draws across NumPy versions.
    raw = np.random.PCG64(seed).random_raw(shape)
    return (raw >> 32).astype(np.uint32)


def start(site):
    return (rand(802045+site,(POP,16)) >> 24).astype(np.uint8)


def unpack(p):
    return np.stack([p&15,p>>4],axis=-1).reshape(-1,32).astype(np.int16)


def pack(p):
    return (p[:,::2]+(p[:,1::2]<<4)).astype(np.uint8)


def select(p, R, generation, site):
    order = np.argsort(-R,kind='stable')
    k = min(20, int(np.sum(R>0)))
    assert k>0
    v=unpack(p)
    seed=942395453+site*100000+generation*9
    parents = order[rand(seed,(2,POP))%k]
    mask = rand(seed+1,(POP,32)) >> 31
    child = np.where(mask,v[parents[0]],v[parents[1]])
    m = rand(seed+2,(POP,32)) % 1000
    inc = ((rand(seed+3,(POP,32))>>31).astype(np.int16)*2-1)
    child = np.clip(child+(m<104)*inc,0,15)
    child = np.where(m<29, (rand(seed+4,(POP,32))%16).astype(np.int16),child)
    child[:min(k,4)]=v[order[:min(k,4)]]
    return pack(child)


def schedule(site, gen, rows=POP, nw=WORLDS):
    final=(gen==GENS)
    base=(30000000 if final else 1000000+site*100000+gen*128)
    seed=0x452153+base
    permutation = np.argsort(rand(seed,(nw,rows)),axis=1,kind="stable")
    args=np.empty((nw,rows//4,4),np.int32)
    args[:,:,0]=(base+np.arange(nw))[:,None]
    args[:,:,1]=0 if gen<24 else (1 if gen<64 else 2)
    args[:,:,2]=(rand(seed+1,(nw,rows//4))&0x7fffffff).astype(np.int32)
    return permutation,args


def prepare(populations, sites, gen):
    pools, groups, ranks=[],[],[]
    for pop,site in zip(populations,sites):
        n=pop.shape[1]
        perm,args=schedule(site,gen,n,1024 if gen==GENS else WORLDS)
        for clamp in range(2):
            args[:,:,3]=clamp
            pools.append(pop[clamp][perm])
            groups.append(args.copy())
        ranks.append(np.argsort(perm,axis=1))
    return np.ascontiguousarray(pools).reshape(-1,16),np.ascontiguousarray(groups).reshape(-1,4),ranks


def assess(lib, name, populations, sites, gen):
    dna, groups, ranks=prepare(populations,sites,gen)
    raw=trial(lib,name,dna,groups)
    assert np.all(raw[:,0]==np.maximum(raw[:,10]-49152,0))
    assert np.all(raw[:,2]+raw[:,3]==(raw[:,10]==0))
    assert np.all((raw[:,1]>0)&(raw[:,1]<=192))
    assert np.all(raw[:,6]==1+raw[:,4]-raw[:,5])
    slabs=raw.reshape(len(sites),2,-1,populations[0].shape[1],len(STATS))
    assert np.all(slabs[:,1,:,:,6]==1)
    totals=[]; digests=[]
    for slab,rank in zip(slabs,ranks):
        t=np.take_along_axis(slab,rank[None,:,:,None],axis=2)
        totals.append(t.sum(1,dtype=np.int64))
        digests.append(np.array([np.frombuffer(hashlib.sha256(row.tobytes()).digest(),np.uint8) for row in t]))
    return np.array(totals),np.array(digests)


def generation(pop, totals, gen, site):
    return np.stack([select(pop[i],totals[i,:,0],gen,site) for i in range(2)])


def training(sites, folder, so):
    folder.mkdir(exist_ok=False,parents=True)
    lib=ct.CDLL(str(so))
    env=dict(probe=check(str(so)),utc_start=time.time(),sites=sites)
    print(json.dumps(env),flush=True)
    book=[{k:np.empty((GENS,*v),TYPES[k]) for k,v in FIELDS.items()} for site in sites]
    pop=[np.stack([start(i)]*2) for i in sites]
    ticks=[]
    for g in range(GENS):
        t=time.time()
        sums,hashes=assess(lib,'evaluate',pop,sites,g)
        for k,i in enumerate(sites):
            book[k]['pop'][g]=pop[k]
            book[k]['totals'][g]=sums[k]
            book[k]['ledgers'][g]=hashes[k]
            pop[k]=generation(pop[k],sums[k],g,i)
        elapsed=time.time()-t
        ticks.append([g,t,elapsed,int(sums[:,:,:,1].sum())])
        if g%8==0 or g==GENS-1:
            print('gen',g,'secs',round(elapsed,3),'R head means',sums[:,:,:,0].max(2).mean(0)/WORLDS,
                  'population N',sums[:,0,:,6].mean()/WORLDS,flush=True)
    env['utc_end']=time.time()
    env['ticks']=ticks
    for site,ledger in zip(sites,book):
        np.savez_compressed(folder/f"island_{site}.npz",**ledger)
    (folder/"receipt.json").write_text(json.dumps(env,indent=2,sort_keys=True)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("sites")
    parser.add_argument("output",type=Path)
    parser.add_argument("library",type=Path)
    a=parser.parse_args()
    training([int(j) for j in a.sites.split(",")],a.output,a.library.resolve())
