from run import *
def invariants(final=False):
 lib=ct.CDLL('./unit.so')
 assert lib.init8()==0
 p=ct.c_void_p;i=ct.c_int
 lib.invariants.argtypes=[p,i,i,p];lib.invariants.restype=None
 lib.reduction.argtypes=[p,i,i]
 cases={t:encode(t) for t in tags} if final else {g:(k,np.r_[e3,extra]) for k,g in enumerate(groups,4)}
 out={}
 for t,(mode,g) in cases.items():
  buf=np.zeros(57);buf[:len(g)]=g
  err=np.zeros(2)
  lib.invariants(buf.ctypes.data,mode,100000,err.ctypes.data)
  buf[52:]=0
  n=lib.reduction(buf.ctypes.data,4+mode%2,2048)
  assert not err.any() and n>0
  out[t]=[100000,*err.tolist(),n]
 return out
if __name__=='__main__':print(invariants())
