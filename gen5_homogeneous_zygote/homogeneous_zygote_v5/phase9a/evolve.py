"""Replayable integer selection. Reproduction sees only the sum of positive terminal surpluses."""
import argparse, ctypes as ct, hashlib, json, os, time
from pathlib import Path
import numpy as np
from probe import check, trial

POP, WORLDS, GENS, SITES = 128, 16, 128, 4
STATS = "surplus steps soft hard births lost cells links acid rent remaining hurt".split()
MASK = (1 << 32)-1
FIELDS = dict(pop=(3,POP,96), totals=(3,POP,len(STATS)), ledgers=(3,32), samples=(3,32))
TYPES = dict(pop=np.uint8, totals=np.int64, ledgers=np.uint8, samples=np.uint8)


def digest(x):
    return hashlib.sha256(x).hexdigest()


def rand(seed, shape):
    # The raw PCG stream plus explicit integer arithmetic fixes all draws across NumPy versions.
    raw = np.random.PCG64(seed).random_raw(shape)
    return (raw >> 32).astype(np.uint32)


def start(site):
    raw=rand(2210059013+site,(POP,96))
    return ((raw>>25).astype(np.int16)-64).astype(np.int8).view(np.uint8)


def select(p, R, generation, site):
    size=len(p)
    order=np.argsort(-R,kind='stable')
    k=min(20, int(np.sum(R>0)))
    if k==0:
        return start(1000000+1000*site+generation)[:size]
    v=p.view(np.int8).astype(np.int16)
    seed=2321237031+site*100000+generation*16
    parents=order[rand(seed,(2,size))%k]
    swap=(rand(seed+1,(size,96))>>31).astype(bool) & ((rand(seed+2,(size,1))%4)==0)
    x=np.where(swap,v[parents[1]],v[parents[0]])
    mask=rand(seed+3,x.shape)%10000
    fine=(rand(seed+4,x.shape)%7).astype(np.int16)-3
    broad=(rand(seed+5,x.shape)%49).astype(np.int16)-24
    reset=(rand(seed+6,x.shape)>>24).astype(np.int16)-128
    child=np.where(mask<62,reset,np.clip(x+np.where(mask<305,broad,np.where(mask<1175,fine,0)),-128,127))
    child[:min(k,4)]=v[order[:min(k,4)]]
    return child.astype(np.int8).view(np.uint8)


def schedule(site, gen, rows=POP, nw=WORLDS):
    # 1..SITES are formal. Development sites use their own namespace.
    assert nw%16==0
    base=(1230000000 if gen==GENS and site<100 else
          1220000000+site*100000+gen*128 if site<100 else
          1201000000+(site-100)*100000+gen*128)
    seed=0x452153+base
    permutation = np.argsort(rand(seed,(nw,rows)),axis=1,kind="stable")
    args=np.empty((nw,rows//4,4),np.int32)
    args[:,:,0]=(base+np.arange(nw))[:,None]
    args[:,:,1]=np.resize([0,1,2,2,3,3,3,3]+[4]*8,nw)[:,None]
    args[:,:,2]=(rand(seed+1,(nw,rows//4))&0x7fffffff).astype(np.int32)
    # Randomized Latin rotation, 4 lives at each cap within every 16-world block.
    caps=np.array([4,16,64,256])[np.argsort(rand(seed+2,(nw//4,4)),axis=1,kind="stable")].reshape(-1)
    args[:,:,3]=caps[:,None]
    return permutation,args


def prepare(populations, sites, gen):
    pools, groups, ranks=[],[],[]
    for pop,site in zip(populations,sites):
        n=pop.shape[1]
        perm,args=schedule(site,gen,n,256 if gen==GENS else WORLDS)
        for arm in range(3):
            alt=args.copy()
            if arm!=1:alt[:,:,3]=256 if arm==0 else 1
            pools.append(pop[arm][perm])
            groups.append(alt)
        ranks.append(np.argsort(perm,axis=1))
    return np.ascontiguousarray(pools).reshape(-1,96),np.ascontiguousarray(groups).reshape(-1,4),ranks


def assess(lib, name, populations, sites, gen, capture=False):
    dna, groups, ranks=prepare(populations,sites,gen)
    raw=trial(lib,name,dna,groups)
    assert np.all(raw[:,0]==np.maximum(raw[:,10]-131072,0))
    assert np.all(raw[:,10]>=0)
    assert np.all((raw[:,1]>0)&(raw[:,1]<=768))
    assert np.all(raw[:,6]==1+raw[:,4]-raw[:,5])
    slabs=raw.reshape(len(sites),3,-1,populations[0].shape[1],len(STATS))
    assert np.all(slabs[:,2,:,:,6]==1)
    totals=[]; digests=[];samples=[]
    for slab,rank in zip(slabs,ranks):
        t=np.take_along_axis(slab,rank[None,:,:,None],axis=2)
        totals.append(t.sum(1,dtype=np.int64))
        digests.append(np.array([np.frombuffer(hashlib.sha256(row.tobytes()).digest(),np.uint8) for row in t]))
        if capture:samples.append(np.array([np.frombuffer(hashlib.sha256(row[gen%len(row), :32].tobytes()).digest(),np.uint8) for row in slab]))
    if capture:return np.array(totals),np.array(digests),np.array(samples)
    return np.array(totals),np.array(digests)


def generation(pop, totals, gen, site):
    return np.stack([select(pop[i],totals[i,:,0],gen,site) for i in range(3)])


def training(sites, folder, so):
    folder.mkdir(exist_ok=False,parents=True)
    lib=ct.CDLL(str(so))
    env=dict(probe=check(str(so)),utc_start=time.time(),sites=sites)
    print(json.dumps(env),flush=True)
    book=[{k:np.empty((GENS,*v),TYPES[k]) for k,v in FIELDS.items()} for site in sites]
    pop=[np.stack([start(i)]*3) for i in sites]
    ticks=[]
    for g in range(GENS):
        t=time.time()
        sums,hashes,sub=assess(lib,'evaluate',pop,sites,g,True)
        for k,i in enumerate(sites):
            book[k]['pop'][g]=pop[k]
            book[k]['totals'][g]=sums[k]
            book[k]['ledgers'][g]=hashes[k]
            book[k]['samples'][g]=sub[k]
            pop[k]=generation(pop[k],sums[k],g,i)
        if 4 in sites and 1 in sites and (g+1)%8==0:
            # Atomic handoff for the independent scalar worker on the shared island.
            k=sites.index(4)
            f=folder.parent/'chunks'
            f.mkdir(exist_ok=True)
            path=f/f'{g:03d}.tmp.npy'
            np.save(path,book[k]['pop'][g-7:g+1])
            path.replace(f/f'{g:03d}.npy')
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
