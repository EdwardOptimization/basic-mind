"""The sole common workload. One zeroed private buffer for each of 512 short lives."""
import ctypes as ct, hashlib,json,sys,time,concurrent.futures
import numpy as np
from pathlib import Path

def ptr(x):return ct.c_void_p(x.ctypes.data)
def trial(lib,name,p,args):
    count=len(p);out=np.zeros((count,14),dtype=np.int32)
    assert p.dtype==np.uint8 and p.flags.c_contiguous and args.flags.c_contiguous and args.dtype==np.int32
    assert args.shape==(count//4,5) and p.shape==(count,80) and count%32==0
    assert name=='evaluate' and lib.evaluate(ptr(p),ptr(args),ptr(out),count)==0
    return out
def micro(path,local):
    lib=ct.CDLL(str(Path(path).resolve()/'tidal.so'))
    assert lib.warm()==0
    n=512
    p=(np.random.PCG64(16110422).random_raw((n,80))>>56).astype('u1')
    w=np.arange(n//4,dtype='i4')
    a=np.stack((1611000000+w, w%5,151*w+3,w*0+16,w*0+1),axis=1)
    def once(cpu):
        body=np.zeros((n,lib.pool_size()),'u1');out=np.zeros((n,14),'i4')
        t=time.perf_counter()
        if cpu:rc=lib.scalar_probe(ptr(p),ptr(a),ptr(out),n,ptr(body))
        else:rc=lib.proof(ptr(p),ptr(a),ptr(out),n,None,ptr(body))
        seconds=time.perf_counter()-t
        assert rc==0 and np.all((out[:,1]>0)&(out[:,1]<=192))
        h=lambda x:hashlib.sha256(x).hexdigest()
        return dict(seconds=seconds,steps=192,lives=n,bytes=body.nbytes,pool=h(body),ledger=h(out),dna=h(p),spec=h(a)),body,out
    with concurrent.futures.ThreadPoolExecutor(1) as t:
        if local:f=t.submit(once,True)
        gp,b,z=once(False);result={'gpu':gp}
        if local:
            cp,b0,z0=f.result()
            assert np.array_equal(b,b0) and np.array_equal(z0,z)
            result['cpu']=cp
    return result
if __name__=='__main__':
    start=Path(sys.argv[1])/'probe.started'
    with start.open('x') as f:f.write(str(time.time()))
    print(json.dumps(micro(sys.argv[1],sys.argv[2]=='local')))
