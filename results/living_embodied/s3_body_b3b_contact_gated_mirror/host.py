from protocol import *
lib=ct.CDLL('./.cache/native.so')
def fixture(dna,arm,a,y,units=1,v=0):
 n=(y.shape[1]-3)//3
 out=np.empty((500,n))
 lib.fixture(ptr(dna),int(arm),n,ptr(a),ptr(y),ct.c_double(units),ct.c_double(v),ptr(out))
 return out
def native(body,n,dna,arms,seeds,mode=0,steps=None,record=None,trace=None):
 steps=steps or length(n)
 a=np.stack([schedule(s,n,mode in (6,8))[:steps] for s in seeds])
 jobs=np.array([[i,j,arm,mode] for i,arm in enumerate(arms) for j in range(len(seeds))],'i')
 assert dna.shape==(len(arms),76) and dna.dtype==np.float32 and dna.flags.c_contiguous
 assert record is None or len(jobs)==1
 out=np.zeros((len(jobs),32))
 hashes=np.empty((len(jobs),32),'u1')
 lib.run(f'raw/{body}.xml'.encode(),len(jobs),n,ptr(dna),ptr(a),ptr(jobs),steps,ptr(out),ptr(hashes),ptr(record) if record is not None else None,ptr(trace) if trace is not None else None)
 assert np.isfinite(out).all() and not out[:,28].any() and not out[:,30].any() and (out[:,29]==((24000 if n>=16 else 12000) if mode!=6 and steps==length(n) else 0)).all()
 return out.reshape(len(arms),len(seeds),32),hashes.reshape(len(arms),len(seeds),32)
def check(d,arms,a,y,testgpu=True):
 n=(y.shape[1]-3)//3
 native_u=np.stack([fixture(b,i,a,y) for b,i in zip(d,arms)])
 ext=perm=scale=0.
 rng=np.random.default_rng(788)
 for r in range(48):
    p=rng.permutation(n)
    ap=a.copy();ap[:,3:3+n]=a[:,3+p]
    yp=y[:,np.r_[0:3,3+p,3+n+p,3+2*n+p]].copy()
    for b,i,u in zip(d,arms,native_u):
        perm=max(perm,abs(fixture(b,i,ap,yp)-u[:,p]).max())
 for b,i,u in zip(d,arms,native_u):
    for v in (-1000,1000):ext=max(ext,abs(fixture(b,i,a,y,v=v)-u).max())
    ys=y.copy();ys*=np.geomspace(.1,100,ys.shape[1])
    scale=max(scale,abs((fixture(b,i,a,ys)-u)[1:]).max())
 ret=dict(external=ext,permutation=perm,units=scale)
 if testgpu:
    from engine import fixture_gpu
    ret['parity']=abs(fixture_gpu(d,arms,a,y)-native_u).max()
 return ret
