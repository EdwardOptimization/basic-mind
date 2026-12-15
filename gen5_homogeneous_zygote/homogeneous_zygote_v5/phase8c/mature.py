"""Development populations have no path into the formal founders."""
import time,sys,ctypes as ct
from pathlib import Path
import numpy as np
from evolve import start, select, schedule, trial, POP, WORLDS

def run(lib, path, site, gens):
    assert 100<=site<180 and 0<gens<=128
    t=time.monotonic()
    pop=start(site)
    book=[]
    for gen in range(gens):
        perm,args=schedule(site,gen)
        args[:,:,3]=256
        raw=trial(lib,'evaluate',pop[perm].reshape(-1,80),args.reshape(-1,4))
        rows=np.take_along_axis(raw.reshape(WORLDS,POP,12),np.argsort(perm,axis=1)[:,:,None],axis=1)
        sums=rows.sum(0)
        R=sums[:,0]
        book.append((pop,sums))
        if gen%8==0 or gen==gens-1:
            print(site,gen,round(time.monotonic()-t,2),np.round(sums.mean(0)[[0,3,6,8]]/WORLDS,2),R.max()//WORLDS,flush=True)
            np.savez(str(path)+'.tmp',pop=np.stack([k[0] for k in book]),totals=np.stack([k[1] for k in book]))
            Path(str(path)+'.tmp.npz').replace(path)
        pop=select(pop,R,gen,site)

if __name__=='__main__':
    run(ct.CDLL(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]))
