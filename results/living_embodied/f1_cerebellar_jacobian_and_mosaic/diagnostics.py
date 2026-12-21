"""Post-hoc diagnostics on saved dev records only. No controller inputs."""
from analyze import *
def extra_analysis():
 out=[]
 # Leave out a full +/- pair, fit only the remaining directions at this state.
 for (test,h,seed,time),rows in group(read('dev_branches'),'test','H','seed','time').items():
  n=6 if test=='crawler' else 8
  x=arr(rows,['v'+str(i) for i in range(n)]);y=(arr(rows,['px','py','pa'])-arr(rows,['mx','my','ma']))/.64
  z=[]
  for i in range(16):
   mask=np.arange(16)!=i
   z.append(x[i]@np.linalg.lstsq(x[mask],y[mask],rcond=None)[0])
  co=(z*y).sum(1)/(np.linalg.norm(z,axis=1)*np.linalg.norm(y,axis=1))
  out.append(dict(test=test,H=h,seed=seed,time=time,loo_cos=co.mean(),loo_sqerr=((z-y)**2).sum(),true_ss=(y*y).sum()))
 save('external_loo',out)
 result=[]
 trace=read('replay_trace')
 for (test,h),s in group(out,'test','H').items():
  tr=[r for r in trace if r['test']==test and r['H']==h and r['start']=='270']
  u=[r for r in read('seed_cosine') if r['test']==test and r['H']==h and r['method']=='VectorJ']
  d=arr(u,['t30','t90','t150']).mean(0)
  result.append(dict(test=test,H=h,t30=d[0],t90=d[1],t150=d[2],loo_cos=arr(s,['loo_cos']).mean(),loo_error_ratio=arr(s,['loo_sqerr']).sum()/arr(s,['true_ss']).sum(),fit_count=arr(tr,['fit_count']).sum(),residual_ratio=np.sqrt(arr(tr,['residual_ss']).sum()/arr(tr,['predicted_ss']).sum())))
 save('posthoc',result)
if __name__=='__main__':extra_analysis()
