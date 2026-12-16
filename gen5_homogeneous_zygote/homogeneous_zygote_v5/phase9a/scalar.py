"""Full scalar trajectory audit of the shared island, concurrent with selection."""
import sys
from evolve import *
from pin import OUT,dump
def run(so):
    loc=OUT/'selection'; chunks=loc/'chunks'
    lib=ct.CDLL(str(so))
    pop=np.stack([start(4)]*3)
    begin=time.time();log=[]
    for g in range(GENS):
        if g%8==0:
            file=chunks/f'{g+7:03d}.npy'
            while not file.is_file():
                if time.time()-begin>1800:raise TimeoutError(str(file))
                time.sleep(1)
            batch=np.load(file,allow_pickle=False)
        np.testing.assert_array_equal(pop,batch[g%8])
        sums,hashes,sub=assess(lib,'cpu',[pop],[4],g,True)
        log.append(dict(g=g,dna=digest(pop.tobytes()),totals=digest(sums[0].tobytes()),
                        hashes=hashes[0].tobytes().hex(),samples=sub[0].tobytes().hex()))
        pop=generation(pop,sums[0],g,4)
        if g%8==7:print(g,round(time.time()-begin,3),flush=True)
    dump(loc/'scalar_4.json',dict(start=begin,end=time.time(),replayed=len(log)*POP*3*WORLDS,rows=log),True)
    for i in range(7,GENS,8):(chunks/f'{i:03d}.npy').unlink()
    chunks.rmdir()
if __name__=='__main__':run(sys.argv[1])
