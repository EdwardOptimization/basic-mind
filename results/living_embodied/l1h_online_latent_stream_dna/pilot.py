from engine import *
if __name__=='__main__':
 jobs=[(s,0,50000+s,(1,3),np.zeros(26)) for s in range(1,13)]
 t=time.time()
 r,l=simulate(jobs,log=True)
 print('wall',time.time()-t)
 for d,a in zip(r,l):
  print(' '.join(f'{d[k]:.3f}' for k in 'health_v health_surprise storm_surprise awake early late_v pure_v switch_ms explained'.split()),np.percentile(a[:,8],[50,99]),np.percentile(a[3100:9000,3],[1,10,50]))
 print(r[0])
 for x in l[0,::10]:
  h,y=net(x[11:49].astype('f'))
  assert np.array_equal(np.tanh(y),x[57:]),(np.tanh(y),x[57:])
