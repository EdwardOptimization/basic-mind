from protocol import *
import ctypes as ct
lib=ct.CDLL('./cache/native.so')
ptr=ct.c_void_p
def p(x):
 assert x.flags.c_contiguous
 return ptr(x.ctypes.data)
def birth(seed):
 f=np.empty((128,16),'f')
 lib.birth(int(seed),p(f))
 return f
def trial(name,dna,job,seeds,delay=125,control='normal'):
 k=dict(quad=8,crawler=6,hex=12)[name]
 assert name in bodies or Path('unseal.sha256').exists()
 x=np.stack([schedule(s,delay,control) for s in seeds])
 w=np.stack([birth(s) for s in seeds])
 a=np.ascontiguousarray(dna,'f').reshape(-1,154)
 j=np.ascontiguousarray(job,'i').reshape(-1,5)
 out=np.zeros((len(j),24));hashes=np.empty((len(j),32),'u1')
 lib.run(f'raw/{name}.xml'.encode(),len(j),k,p(a),p(w),p(x),p(j),x.shape[1],delay,p(out),p(hashes))
 assert np.isfinite(out).all() and not out[:,8].any() and not out[:,13].any()
 return out,hashes
def fixture(dna,f,a,y,k,arm,units=1,ext=0,digest=False):
 out=np.zeros((500,k));h=np.zeros(32,'u1')
 lib.fixture(p(dna),p(f),p(a),p(y),k,arm,ct.c_double(units),ct.c_double(ext),p(out),p(h) if digest else None)
 return out,h.tobytes()
