import numpy as np, ctypes as ct
from run import anchor,ref
def unit():
 m=ct.CDLL('./unit.so')
 f=m.audit_delta;f.argtypes=[ct.c_void_p]*2;f.restype=None
 records={}
 for k in ('S1_r1','S1_r2','E3','J18r1'):
  g=np.load({'E3':anchor,'J18r1':ref}.get(k,'raw/'+k+'.npz'))['dna']
  assert g.shape==(52,) and g.dtype==np.float32 and np.isfinite(g).all() and g.flags.c_contiguous
  a=np.zeros(2,'f')
  f(g.ctypes.data,a.ctypes.data)
  assert (a==0).all()
  records[k]=dict(cases=100000,odd=float(a[0]),drift=float(a[1]))
 return records
