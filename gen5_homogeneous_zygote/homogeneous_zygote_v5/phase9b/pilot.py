"""Development only. These parents can never reach the formal population."""
from evolve import *
def micro(path,site,generations,out):
    assert site>=100
    lib=ct.CDLL(str(path.resolve()/'split.so'))
    x=start(site)
    history=[];beg=time.time()
    for g in range(generations):
        y=one_batch([np.repeat(x[None],4,axis=0)],[site],g,(3,),lib,'evaluate')[0,0]
        totals=y.sum(0,dtype=np.int64)
        history.append((x,totals))
        if g%8==0 or g==generations-1:print(g,'%d/%d'%(np.sum(totals[:,0]>0),POP),totals[:,0].max()/WORLDS,totals[:,0].mean()/WORLDS,round(time.time()-beg,2),flush=True)
        x=select(x,totals[:,0],g,site)
    x,z=history[-1];order=np.argsort(-z[:,0],kind='stable')[:8]
    a=one_batch([np.repeat(x[order][None],4,axis=0)],[site],GENS+1,(3,),lib,'evaluate',128)[0,0]
    best=order[np.argmax(a[:,:,0].sum(0))]
    np.savez_compressed(out,site=site,pop=np.array([i for i,_ in history]),totals=np.array([v for _,v in history]),runoff=a,best=best)
    out.with_suffix('.bin').write_bytes(x[best].tobytes())
    print('runoff',a[:,:,0].mean(0))
if __name__=='__main__':
    import sys
    micro(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),Path(sys.argv[4]))
