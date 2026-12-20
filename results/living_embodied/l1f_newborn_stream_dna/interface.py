import ctypes as C, numpy as np
P=C.c_void_p; I=C.c_int; D=C.c_double
lib=C.CDLL('./brain.so')
for name,types,ret in [('make',[P,I,P],P),('release',[P],None),('tick',[P,P,D,P,I,P,P],None),('check',[P,P,P],None)]:
    f=getattr(lib,name); f.argtypes=types; f.restype=ret
class Motor:
    def __init__(self,g,mode,seed,learn=True):
        assert g.dtype==np.float32 and g.shape==(40,) and g.flags.c_contiguous and 0<=mode<=2
        self.r=np.random.default_rng(719000+seed)
        phi=self.r.uniform(-np.pi,np.pi,3)
        self.b=lib.make(g.ctypes.data,mode,phi.ctypes.data)
        self.learn=int(learn)
        self.a=np.empty(8); self.diag=np.empty(6)
        self.pa=self.a.ctypes.data; self.pd=self.diag.ctypes.data
    def __del__(self):
        if hasattr(self,'b'):lib.release(self.b)
    def act(self,o,v):
        assert o.shape==(38,) and o.dtype==np.float32 and o.flags.c_contiguous
        x=self.r.standard_normal(8)
        lib.tick(self.b,o.ctypes.data,v,x.ctypes.data,self.learn,self.pa,self.pd)
        return self.a
def dopamine(mode,before,after,speed):
    u=(1+after)*.5
    return (1 if mode!=1 else .65)*speed*u*u+(.05 if mode!=2 else .18)*(after-1)+(1.2 if mode!=2 else 7)*(after-before)
