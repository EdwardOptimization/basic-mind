from analyze import *
from scipy.stats import binomtest,t as student
from validate import preflight
from statistics import mean
def ci(x):
 x=np.array(x);half=student.ppf(.975,len(x)-1)*x.std(ddof=1)/np.sqrt(len(x))
 return x.mean()-half,x.mean()+half
def behavior(l):
 table=[];contrasts=[];curve=[]
 arms_by=group(l,'test','arm')
 for (t,arm),rr in arms_by.items():
  assert len(rr)==32
  s=dict(test=t,arm=arm,**{k:sum(int(r[k]) for r in rr) for k in ['full','success','health','storm','health_active','storm_active','health_write','storm_write','reopen','restart']},
         **{k:avg(rr,k) for k in ['P','Z','PZ','injured','pulses','fits']},
         min_active=min(r['injured'] for r in rr),p99=max(r['p99'] for r in rr),silent=max(r['silent'] for r in rr),torque=max(r['torque'] for r in rr))
  s['lo'],s['hi']=ci([r['PZ'] for r in rr])
  for key in ('W','BaseRead'):s[key]=avg(rr,key) if arm=='VectorJ+Inv' else None
  if arm=='VectorJ+Inv':
   s['inv']=s['P']-s['W'];s['inv_lo'],s['inv_hi']=ci([r['P']-r['W'] for r in rr])
  else:s['inv']=s['inv_lo']=s['inv_hi']=None
  if t=='rear':
   curve.append(dict(arm=arm,**{k:sum(r[k] for r in rr) for k in ['p30','p60','p90','p150','p210']},mean_T=avg(rr,'T'),median_T=np.median([r['T'] for r in rr]),achieved=sum(r['T']<240 for r in rr)))
  table.append(s)
  if arm in ('VectorJ','VectorJ+Inv'):
   for other in ('ScalarMatched','ShuffledJ','J18r1','E3'):
    cmp=arms_by[t,other]
    assert [v['seed'] for v in rr]==[v['seed'] for v in cmp]
    d=np.array([x['success']-y['success'] for x,y in zip(rr,cmp)])
    dv=np.array([x['P']-y['P'] for x,y in zip(rr,cmp)])
    wins=int(sum(d>0));losses=int(sum(d<0));lo,hi=ci(dv)
    p=binomtest(wins,wins+losses).pvalue if wins+losses else 1.
    contrasts.append(dict(test=t,arm=arm,other=other,wins=wins,losses=losses,p=p,delta=dv.mean(),lo=lo,hi=hi))
 assert len(contrasts)==32
 q=0
 for i,row in enumerate(sorted(contrasts,key=lambda r:r['p'])):
  q=max(q,min(1.,row['p']*(32-i)));row.update(holm=q,significant=bool(q<=.05))
 return table,contrasts,curve
def main():
 for n in ('aligned','initial','inputs','raw','frozen','blind'):check(n)
 dec=preflight();assert dec['pass']
 ls=lives(['exam'],True);assert len(ls)==1024
 st,de,se,_=direction_blind()
 b,c,cv=behavior(ls);rr=risk(ls)
 ds=[]
 for (test,),r in group(st,'test').items():
  a=[x for x in ls if x['arm']=='VectorJ' and x['test']==test]
  total=lambda k:sum(x[k] for x in a)
  ds.append(dict(test=test,**{key:avg(r,key) for key in ['D','online_D','cos','shuffle','loo']},ratio=np.sqrt(total('residual')/total('signal')),baseline=np.sqrt(total('corrected')/total('raw')),fits=int(total('fits'))))
 for name,rows in [('lives',ls),('behavior',b),('comparisons',c),('curve',cv),('repair',rr),('blind_states',st),('blind_directions',de),('blind_cosine',se),('blind_D',ds)]:save(name,rows)
 f1=Path('../f1_cerebellar_jacobian_and_mosaic/results')
 def numeric(name,path=R):
  def value(v):
   if v in ('True','False'):return v=='True'
   try:return float(v)
   except ValueError:return v
  with open(path/(name+'.csv')) as fp:return [{k:value(v) for k,v in r.items()} for r in csv.DictReader(fp)]
 dump('summary',dict(decision=dec,development=numeric('screen'),direction=numeric('direction_gate'),F1=dict(direction=numeric('direction_gate',f1),snr=numeric('posthoc',f1)),blind=dict(opened=True,seeds=[6101,6132],n=32,lives=len(ls),behavior=b,curve=cv,contrasts=c,repair=rr,volume=ds)))
def direction_blind():
 files=['exam']
 states=[];detail=[];seed=[];summary=[]
 for name in files:
  if not (R/(name+'_state.csv')).exists():continue
  keys=['test','profile','H','seed','time']
  b,q=(group(read(name+s),*keys) for s in ['_branches','_null'])
  for r in read(name+'_state'):
   key=tuple(r[k] for k in keys);test,p,h,s,t=key
   n=6 if test=='crawler' else 8
   meta=dict(test=test,**spec(p,h),seed=int(s),time=int(t))
   amp=meta['a'];rows=b[key]
   v=arr(rows,['v'+str(i) for i in range(n)])
   y=(arr(rows,['px','py','pa'])-arr(rows,['mx','my','ma']))/(2*amp)
   w=arr([r],['w'+str(i) for i in range(24)]).reshape(3,8)[:,:n]
   perm=arr([r],['perm'+str(i) for i in range(n)])[0].astype(int)
   cov=np.cov(arr(q[key],['x','y','yaw']).T)+1e-12*np.eye(3)
   def bits(j):return (np.linalg.slogdet(cov+amp**2/n*j@j.T)[1]-np.linalg.slogdet(cov)[1])/(2*np.log(2))
   sec=np.linalg.lstsq(v,y,rcond=None)[0].T
   proj=v@np.linalg.pinv(v)
   loo=y-(y-v@sec.T)/(1-proj.diagonal()[:,None])
   a=cos(y,v@w.T);z=cos(y,v@w[:,perm].T);l=cos(y,loo)
   states.append(dict(**meta,opened=int(r['gate']),D=bits(sec),online_D=bits(w),cos=a.mean(),shuffle=z.mean(),loo=l.mean()))
   for i in range(16):detail.append(dict(**meta,index=i,cos=a[i],shuffle=z[i],loo=l[i]))
 for (test,p,h,s),rr in group(states,'test','profile','H','seed').items():
  seed.append(dict(test=test,**spec(p,h),seed=s,**{k:avg(rr,k) for k in ['cos','shuffle','loo','D','online_D']},**{'t'+str(x['time']):x['cos'] for x in rr}))
 return states,detail,seed,None
if __name__=='__main__':main()
