import ctypes as ct, hashlib, json, sys, time
import numpy as np


def trial(lib, name, p, args):
    out = np.zeros((len(p),12),dtype=np.int32)
    assert p.dtype==np.uint8 and p.flags.c_contiguous and args.flags.c_contiguous and args.dtype==np.int32
    assert args.size == len(p) and p.shape==(len(p),96) and len(p)%32==0
    rc=getattr(lib,name)(ct.c_void_p(p.ctypes.data),ct.c_void_p(args.ctypes.data),ct.c_void_p(out.ctypes.data),len(p))
    assert rc==0, rc
    return out


def check(filename, count=4096):
    lib=ct.CDLL(filename)
    rng=np.random.Generator(np.random.PCG64(1191000))
    p=rng.integers(256,size=(count,96),dtype='uint8')
    a=np.zeros((count//4,4),np.int32)
    a[:,0]=np.arange(count//4)+1200400000
    a[:,1]=np.arange(count//4)%5
    a[:,2]=np.arange(count//4)*197
    a[:,3]=np.array([1,4,16,64,128,256])[np.arange(count//4)%6]
    r=trial(lib,'evaluate',p,a)
    t=time.perf_counter()
    next_result=trial(lib,'evaluate',p,a)
    sec=time.perf_counter()-t
    ref=trial(lib,'cpu',p,a)
    np.testing.assert_array_equal(r,next_result)
    np.testing.assert_array_equal(r,ref)
    size=lib.pool_size()
    ref_pool=np.zeros((count,size),np.uint8)
    gpu_pool=ref_pool.copy()
    proof=r.copy()
    rc=lib.proof(*[ct.c_void_p(x.ctypes.data) for x in (p,a,proof)],count,ct.c_void_p(ref_pool.ctypes.data),ct.c_void_p(gpu_pool.ctypes.data))
    assert rc==0
    np.testing.assert_array_equal(r,proof)
    np.testing.assert_array_equal(ref_pool,gpu_pool)
    return dict(count=count,pool_bytes=size*count,pool_sha256=hashlib.sha256(gpu_pool.tobytes()).hexdigest(),sha256=hashlib.sha256(ref.tobytes()).hexdigest(),delta=0,
                seconds=sec,means=r.mean(0).tolist(),positive=int((r[:,0]>0).sum()))


if __name__=='__main__':
    print(json.dumps(check(*sys.argv[1:2],int(sys.argv[2]))))
