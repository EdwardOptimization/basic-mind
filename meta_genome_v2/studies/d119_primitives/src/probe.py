from forge import *
def main(root,req,out):
    assert __debug__
    print('probe',hardware(),os.environ.get('OMP_NUM_THREADS'),np.__version__,flush=True)
    s=read(root/req)
    for f,v in s['files'].items():assert sha(HERE/f)==v
    tmp=out/'build';tmp.mkdir()
    gpu=compile_lib(tmp,'gpu')
    ref=compile_lib(tmp,'independent')
    host=compile_lib(tmp,'cpu')
    size=sizes(host)
    assert size==[964,28,304,476,8,144,120]
    w=training(30_100_000,72,[119,70])[None]
    g=control(np.random.default_rng(1197),(1,32),18)
    ticks=384;fork=97
    proofs=[];data=[]
    for cut in range(7):
        a,x,dur=pasture(gpu,g,w,ticks,True,cut,fork)
        for fn in (ref,host):
            b,y,_=pasture(fn,g,w,ticks,True,cut,fork)
            eq(a,b);eq(x,y);del b,y
        eq(a,pasture(gpu,g,w,ticks,False,cut,fork)[0])
        balance(a)
        if not cut:prefix=x[...,:fork,:].copy()
        else:eq(x[...,:fork,:],prefix)
        active=x[...,0]!=0
        eq(active.sum(-1),a[...,2]);assert not x[~active].any()
        assert not ((~active[...,:-1])&active[...,1:]).any()
        eq((x[...,12]>>24&1).sum(-1),a[...,12])
        eq((x[...,12]>>25&1).sum(-1),a[...,13])
        if cut==1:assert not (x[...,fork:,12]>>24).any()
        if cut==4:assert not (x[...,fork:,12]>>25).any()
        sums=a.sum((0,1,2),dtype=np.int64)
        data.append(sums.tolist())
        proofs.append([digest(a),digest(x)])
        print('checked',cut,sums[[2,3,12,13,14,15,19,27]],flush=True)
        if not cut:packet(out/'sample.npz',genes=g,worlds=w,stats=a,example=x[0,0])
        del x,a
    for k in (1,2):
        stable=w.copy();stable[...,5]=k
        a,x,_=pasture(gpu,g,stable,ticks,True)
        for fn in (ref,host):
            b,y,_=pasture(fn,g,stable,ticks,True)
            eq(a,b);eq(x,y);del b,y
        balance(a);proofs.append([digest(a),digest(x)])
        data.append(a.sum((0,1,2),dtype=np.int64).tolist())
        print('fixed phase',k,'OK',flush=True)
    speeds=[]
    for batch in (1,3):
        genes=control(np.random.default_rng(1198),(batch,256))
        fields=training(30_200_000,384*batch,[119,8]).reshape(batch,384,8)
        times=[]
        for trial in range(5):
            a,_,duration=pasture(gpu,genes,fields,384)
            times.append(duration)
        balance(a)
        b,_,dt=pasture(ref,genes[:1,:12].copy(),fields[:1].copy(),384)
        eq(b,a[:1,:12])
        proofs.append([digest(a),digest(b)])
        speeds.append(dict(batch=batch,elapsed=times,steps=int(a[...,3].sum()),
                      million=float(a[...,3].sum()/np.median(times[1:])/1e6),
                      scalar=float(b[...,3].sum()/dt/1e6)))
        print(speeds[-1],flush=True)
    save(out/'result.json',dict(size=size,device=hardware(),trial=data,proof=proofs,speed=speeds))
if __name__=='__main__':main(Path(sys.argv[1]).resolve(),sys.argv[2],Path(sys.argv[3]).resolve())

