from shared import *
cpu=ct.CDLL('./liblife.so')
weights=params()
def ptr(x):return ct.c_void_p(x.ctypes.data)
def parity(dna):
 a=np.random.default_rng(7839).uniform(-3,3,(100000,7)).astype('f')
 a[:,4]*=.2999
 cpu.parity.restype=ct.c_float
 return cpu.parity(ptr(dna),ptr(a),len(a))
def life(seed,dna,mode=0,dead=front,T=16500,perturb=False,save=None):
 m,d=model(seed,perturb)
 assert dna.dtype==np.float32 and dna.size==52 and dna.flags.c_contiguous
 env,goals=events(seed,T)
 out=np.zeros(18,'f');times=np.empty((T,2),'f');first=np.empty(61,'f')
 trace=np.empty((T,5),"f")
 rc=cpu.life(ct.c_void_p(m._address),ct.c_void_p(d._address),ptr(weights),ptr(dna),ptr(env),ptr(goals),T,int(dead),mode,ptr(out),ptr(times),ptr(first),ptr(trace))
 assert rc==0 and not np.any(d.warning.number),rc
 stats=decode(out,T)[0]
 row=dict(seed=seed,**dict(zip(names,stats)),p99_ms=float(np.percentile(times[:,0],99)),total_p99_ms=float(np.percentile(times[:,1],99)))
 if save:np.savez_compressed(save,trace=trace,times=times,dna=dna,first=first)
 return row,first,times
if __name__=='__main__':
 print(parity(prior(0)))
 t=time.time();row,f,_=life(1,prior(0),dead=inj(1),T=9250,perturb=True)
 print(row,f,time.time()-t)
