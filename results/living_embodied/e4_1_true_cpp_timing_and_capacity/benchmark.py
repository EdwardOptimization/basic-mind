import numpy as np, ctypes as ct,time
lib=ct.CDLL('./tmp/bench.so')
assert lib.init()==0
exec(open('decode.inc').read())
N=8
T=16500
D=38
s=30001
gen=np.random.default_rng(20000+s)
w=np.column_stack([gen.normal(size=(T,D))*.0005,gen.normal(size=(T,3))*.2])
w[1500:3000]*=10
a,l=np.random.default_rng(s).uniform([-np.pi,.6],[np.pi,1],(2048,2)).T
g=np.column_stack([l*np.cos(a),l*np.sin(a)])
z=np.random.default_rng(s+50000).standard_normal((T,N,18),dtype='f')
c=np.array([10.,1,1])
dna=decode(np.zeros((480,52))).astype('d')
r=np.zeros((480,22))
def p(x):return ct.c_void_p(x.ctypes.data)
for n in [24,28,30,32,16]:
 lib.omp_set_num_threads(n)
 t=time.perf_counter()
 b=0
 while time.perf_counter()-t<10:
  lib.batch(n,1,T,13500,15000,p(w),p(g),p(z),p(c),p(dna),0,p(r),None)
  b+=n
  assert (r[:n]==r[0]).all() and r[0,19]<1e-6
 dt=time.perf_counter()-t
 print(n,b,dt,b/dt,r[0,6],flush=True)
